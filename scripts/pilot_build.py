"""Part 3 pilot materials: choice sets from any date of 2024Q1-2026Q2, each with a delay, labeled by the
booking model that deployment would have used for that date.

    python scripts/pilot_build.py            # -> results/ml_v2/pilot/

Eligible sets (same route, date and departure period; 2-4 nonstop options; all outcomes known) come
from every quarter in which Part 1's per-quarter selection chose binary LightGBM trial 08, 2024Q1-2026Q2
(results/ml_v2/frames_booking.csv; for 2022-2023 it chose other models, and trial 08 was chosen partly on
those quarters' outcomes, so labeling them with it would leak). They must also have:
  * a delay: some option has MIN_REGRET+ minutes of regret (effective minutes: lateness, early = 0;
    cancellation or diversion = 420). Sets are chosen on outcomes, so regret is larger than in an
    unselected pool; both groups see the same sets, so the comparison between them stays fair, but its
    size may not carry over to unselected sets;
  * an on-time record for every option: the flight number's own record on that route in the lagged
    30-day history window (MIN_FLIGHT_HISTORY+ completed flights), shown unsmoothed as published on-time
    rates are: arrived less than 15 minutes late, out of all scheduled (cancelled or diverted = not on time).
    Most flights have none, and the Part 1 baseline then falls back to the route average, which is the
    same for every option of a set.
Sets are chosen from the data alone (seeded; distinct dates and airport pairs). Only then is the booking model
(binary LightGBM trial 08) refit for each chosen set's quarter exactly as in Part 1 (5-year window, data
published 120 days before the quarter), and its lowest-risk option is the labeled one.

Writes: sets.csv (what is shown, plus the label and the on-time pick), outcomes.csv (hidden), pool.json,
form_control.md and form_ml.md (paper fallback). The web app is built from sets.csv by pilot_webapp.py.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("run_ml", ROOT / "scripts" / "run_ml.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
from flight_delay import rolling  # noqa: E402
from flight_delay.evaluation import choice_sets, effective_minutes  # noqa: E402

OUT = ROOT / "results/ml_v2/pilot"
SEED = 20261118
MODEL = "lightgbm trial 08"
QUARTERS = [str(q) for q in pd.period_range("2024Q1", "2026Q2", freq="Q")]  # Part 1 picked trial 08 in each
N_SETS = 6
MIN_FLIGHT_HISTORY = 20  # same threshold as the historical-frequency baseline
MIN_REGRET = 15          # minutes: the usual line for "late"
LABEL = "Lowest predicted disruption risk among these flights"  # Part 2 wording
PERIODS = {0: "before 12:00", 1: "between 12:00 and 16:59", 2: "at 17:00 or later"}
AIRLINES = {"AA": "American", "DL": "Delta", "UA": "United", "WN": "Southwest", "B6": "JetBlue",
            "AS": "Alaska", "NK": "Spirit", "F9": "Frontier", "G4": "Allegiant", "HA": "Hawaiian",
            "OO": "SkyWest", "YX": "Republic", "MQ": "Envoy", "OH": "PSA", "9E": "Endeavor"}
KEEP = ["flight_id", "flight_date", "origin", "destination", "carrier", "flight_number", "departure_hour",
        "scheduled_departure_hhmm", "scheduled_arrival_hhmm", "history_flight_n_completed", "is_cancelled",
        "is_diverted", "arrival_delay_minutes"]


def hhmm(v):
    v = int(v)
    return f"{v // 100 % 24:02d}:{v % 100:02d}"


def log(msg):
    print(msg, flush=True)


def with_display(df):
    """The flight's own on-time record (< 15 min late out of all scheduled; cancelled or diverted = not on
    time), and whether it has one."""
    n_flights = df.history_flight_n_flights.astype(float)
    n_completed = df.history_flight_n_completed.astype(float)
    return df.assign(
        on_time=100 * df.history_flight_delay_lt15_rate.astype(float) * n_completed / n_flights.where(n_flights > 0),
        own_record=n_completed.ge(MIN_FLIGHT_HISTORY) & df.history_flight_delay_lt15_rate.notna(),
        dep=R.departure_minutes(df).to_numpy())


def eligible(quarter):
    """Eligible sets of one quarter, from the data alone."""
    p = pd.Period(quarter, "Q")
    df = with_display(rolling.load_frame("booking", p.start_time, (p + 1).start_time, extra=False))
    sets = choice_sets(df, by_period=True)
    sets = sets.assign(minutes=effective_minutes(sets))
    g = sets.groupby("choice_set")
    ok = (g.minutes.transform(lambda m: m.notna().all()) & g.flight_id.transform("size").le(4)
          & g.own_record.transform("all")
          & (g.minutes.transform("max") - g.minutes.transform("min")).ge(MIN_REGRET))
    out = sets.loc[ok, KEEP + ["on_time", "dep", "minutes", "choice_set"]].copy()
    out["quarter"] = quarter
    out["set_key"] = quarter + ":" + out.choice_set.astype(str)
    log(f"{quarter}: {g.ngroups:,} sets, {out.set_key.nunique():,} eligible")
    return out, g.ngroups


def labeled(picked):
    """p_ml for the picked flights from the model refit for each quarter."""
    spec_ = json.loads((ROOT / "results/ml_v2/candidates_booking.json").read_text())["candidates"][MODEL]
    parts = []
    for quarter, flights in picked.groupby("quarter"):
        fold = rolling.Fold(quarter, "booking", train_years=spec_.get("train_years", 3.0), floor=True)
        test, _, methods, _ = R.methods_for_fold(fold, {MODEL: spec_}, with_baselines=False)
        p = pd.Series(np.asarray(methods[MODEL][1], dtype=float), index=test.flight_id.values)
        assert flights.flight_id.isin(p.index).all(), f"{quarter}: picked flights missing from the test frame"
        parts.append(flights.assign(p_ml=flights.flight_id.map(p).values))
    return pd.concat(parts)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pools, totals = zip(*(eligible(q) for q in QUARTERS))
    pool = pd.concat(pools, ignore_index=True)
    keys = pool.drop_duplicates("set_key")
    log(f"eligible: {len(keys):,} of {sum(totals):,} sets ({len(keys) / sum(totals):.1%})")
    rng = np.random.default_rng(SEED)
    chosen, dates, routes = [], set(), set()
    for i in rng.permutation(len(keys)):
        k = keys.iloc[i]
        route = frozenset((k.origin, k.destination))  # one direction per airport pair
        if k.flight_date in dates or route in routes:
            continue
        chosen.append(k.set_key)
        dates.add(k.flight_date)
        routes.add(route)
        if len(chosen) == N_SETS:
            break
    picked = labeled(pool[pool.set_key.isin(chosen)])
    rows = []
    for i, key in enumerate(chosen, 1):
        s = picked[picked.set_key == key].sort_values(["dep", "flight_id"]).reset_index(drop=True)
        ml = s.sort_values(["p_ml", "dep"]).index[0]
        a1 = s.sort_values(["on_time", "dep"], ascending=[False, True]).index[0]
        best = s.minutes.min()
        period = pd.cut(s.departure_hour.astype(float), [-1, 11, 16, 24], labels=False).iloc[0]
        for j, r in s.iterrows():
            rows.append({"set": i, "option": "ABCD"[j], "quarter": r.quarter, "flight_date": r.flight_date.date(),
                         "weekday": r.flight_date.strftime("%A, %B %-d"), "period": PERIODS[int(period)],
                         "origin": r.origin, "destination": r.destination, "carrier": r.carrier,
                         "airline": AIRLINES.get(r.carrier, r.carrier), "flight_number": int(r.flight_number),
                         "departs": hhmm(r.scheduled_departure_hhmm), "arrives": hhmm(r.scheduled_arrival_hhmm),
                         "on_time_pct": int(round(r.on_time)),
                         "on_time_flights": int(r.history_flight_n_completed),
                         "p_ml": round(float(r.p_ml), 4),
                         "ml_label": j == ml, "on_time_pick": j == a1,
                         "cancelled": bool(r.is_cancelled), "diverted": bool(r.is_diverted),
                         "arrival_delay_minutes": r.arrival_delay_minutes, "effective_minutes": r.minutes,
                         "regret_minutes": r.minutes - best})
    df = pd.DataFrame(rows)
    shown = ["set", "option", "quarter", "flight_date", "weekday", "period", "origin", "destination", "airline",
             "carrier", "flight_number", "departs", "arrives", "on_time_pct", "on_time_flights", "p_ml", "ml_label",
             "on_time_pick"]
    df[shown].to_csv(OUT / "sets.csv", index=False)
    df[["set", "option", "cancelled", "diverted", "arrival_delay_minutes", "effective_minutes",
        "regret_minutes"]].to_csv(OUT / "outcomes.csv", index=False)
    (OUT / "pool.json").write_text(json.dumps({"quarters": QUARTERS, "sets": int(sum(totals)),
                                               "eligible": int(len(keys)), "seed": SEED,
                                               "min_regret": MIN_REGRET, "min_flight_history": MIN_FLIGHT_HISTORY},
                                              indent=1))
    for arm in ["control", "ml"]:
        lines = ["# Flight choice study", "",
                 "For each trip below, pick the flight you would book. Assume the fares are the same.",
                 "Please answer from what is shown: do not look up these flights, the weather or the news.", ""]
        for i, s in df.groupby("set"):
            f = s.iloc[0]
            lines += [f"## Trip {i}", "",
                      f"You fly from {f.origin} to {f.destination} on {f.weekday}, leaving {f.period}.", ""]
            for _, r in s.iterrows():
                tag = f"  **[{LABEL}]**" if arm == "ml" and r.ml_label else ""
                lines.append(f"- **{r.option}.** {r.airline} {r.carrier} {r.flight_number}: departs {r.departs}, "
                             f"arrives {r.arrives}, on time {r.on_time_pct}% of the time{tag}")
            lines += ["", "Your choice (letter): ____   What mattered most (optional): ____", ""]
        lines += ["## After the last trip", "",
                  "- Did you look up any of these flights, the weather or the news? (yes/no)",
                  "- How long did this take (minutes)?"]
        if arm == "ml":
            lines.append("- How much do you trust the label? (1 = not at all, 5 = completely)")
        (OUT / f"form_{arm}.md").write_text("\n".join(lines) + "\n")
    log(df[shown + ["effective_minutes", "regret_minutes"]].to_string())


if __name__ == "__main__":
    main()
