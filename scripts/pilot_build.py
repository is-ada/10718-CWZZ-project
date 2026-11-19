"""Part 3 pilot materials: choice sets from the last week of our data, scored by the 2026Q2 model.

    python scripts/pilot_build.py            # -> results/ml_v2/pilot/

The 2026Q2 booking model (binary LightGBM trial 08) is refit exactly as in Part 1 (5-year window,
data published 120 days before April 1, 2026), so its scores are the ones deployment would have shown
30 days ahead. Six choice sets (same route, date and departure period, 2-4 nonstop options, all
outcomes known, every option with its own on-time record) are drawn at random, one per departure date,
from June 22-28, 2026. The on-time percentage shown is the flight number's own record on that route in
the lagged history window (at least MIN_FLIGHT_HISTORY completed flights), as airlines disclose it; most
flights have no such record, and the Part 1 baseline then falls back to the route average, which is the
same for every option in a set. Participants are assigned by the web app when they start
(scripts/pilot_webapp.py). Outcomes go to a separate file that participants never see.

Writes: sets.csv (what is shown), outcomes.csv (hidden), form_control.md and form_ml.md (paper fallback).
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
from flight_delay.baselines import historical_frequency  # noqa: E402
from flight_delay.evaluation import choice_sets, effective_minutes  # noqa: E402

OUT = ROOT / "results/ml_v2/pilot"
SEED = 20261118
MODEL = "lightgbm trial 08"
DATES = pd.date_range("2026-06-22", "2026-06-28")
N_SETS = 6
MIN_FLIGHT_HISTORY = 20  # same threshold as the historical-frequency baseline
LABEL = "Lowest chance of cancellation or 1-hour delay"
PERIODS = {0: "before 12:00", 1: "between 12:00 and 16:59", 2: "at 17:00 or later"}
AIRLINES = {"AA": "American", "DL": "Delta", "UA": "United", "WN": "Southwest", "B6": "JetBlue",
            "AS": "Alaska", "NK": "Spirit", "F9": "Frontier", "G4": "Allegiant", "HA": "Hawaiian",
            "OO": "SkyWest", "YX": "Republic", "MQ": "Envoy", "OH": "PSA", "9E": "Endeavor"}


def hhmm(v):
    v = int(v)
    return f"{v // 100 % 24:02d}:{v % 100:02d}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    spec_ = json.loads((ROOT / "results/ml_v2/candidates_booking.json").read_text())["candidates"][MODEL]
    fold = rolling.Fold("2026Q2", "booking", train_years=spec_.get("train_years", 3.0), floor=True)
    test, _, methods, _ = R.methods_for_fold(fold, {MODEL: spec_}, with_baselines=False)
    test = test.assign(p_ml=np.asarray(methods[MODEL][1], dtype=float),
                       on_time_baseline=100 * (1 - historical_frequency(test).p_not_on_time.to_numpy()),
                       # The flight's own record (unsmoothed), as published: not cancelled and < 15 min late.
                       on_time=100 * (1 - test.history_flight_cancel_rate.astype(float))
                       * test.history_flight_delay_lt15_rate.astype(float),
                       own_record=test.history_flight_n_completed.astype(float).ge(MIN_FLIGHT_HISTORY)
                       & test.history_flight_cancel_rate.notna() & test.history_flight_delay_lt15_rate.notna(),
                       dep=R.departure_minutes(test).to_numpy())
    week = test[test.flight_date.isin(DATES)]
    sets = choice_sets(week, by_period=True)
    sets = sets.assign(period=pd.cut(sets.departure_hour.astype(float), [-1, 11, 16, 24], labels=False),
                       minutes=effective_minutes(sets))
    g = sets.groupby("choice_set")
    ok = (g.minutes.transform(lambda m: m.notna().all()) & g.flight_id.transform("size").le(4)
          & g.own_record.transform("all"))
    sets = sets[ok]
    rng = np.random.default_rng(SEED)
    chosen_dates = sorted(rng.choice(sorted(sets.flight_date.unique()), N_SETS, replace=False))
    picked, routes = [], set()
    for date in chosen_dates:
        ids = sets.loc[sets.flight_date == date, "choice_set"].unique()
        for cs in rng.permutation(ids):
            s = sets[sets.choice_set == cs]
            route = (s.origin.iloc[0], s.destination.iloc[0])
            if route not in routes:
                routes.add(route)
                picked.append(s)
                break
    rows = []
    for i, s in enumerate(picked, 1):
        s = s.sort_values(["dep", "flight_id"]).reset_index(drop=True)
        ml = s.sort_values(["p_ml", "dep"]).index[0]
        a1 = s.sort_values(["on_time", "dep"], ascending=[False, True]).index[0]
        best = s.minutes.min()
        for j, r in s.iterrows():
            rows.append({"set": i, "option": "ABCD"[j], "flight_date": r.flight_date.date(),
                         "weekday": r.flight_date.strftime("%A, %B %-d"), "period": PERIODS[int(r.period)],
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
    shown = ["set", "option", "flight_date", "weekday", "period", "origin", "destination", "airline", "carrier",
             "flight_number", "departs", "arrives", "on_time_pct", "on_time_flights", "p_ml", "ml_label",
             "on_time_pick"]
    df[shown].to_csv(OUT / "sets.csv", index=False)
    df[["set", "option", "cancelled", "diverted", "arrival_delay_minutes", "effective_minutes",
        "regret_minutes"]].to_csv(OUT / "outcomes.csv", index=False)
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
    print(df[shown + ["effective_minutes", "regret_minutes"]].to_string())


if __name__ == "__main__":
    main()
