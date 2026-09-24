"""Score every baseline on the 2025 test split with the shared metrics.

    python scripts/run_baselines.py                 # non-ML + logistic regression + LLM
    python scripts/run_baselines.py --skip-llm      # no LLM calls

Writes results/baselines/metrics.json and metrics.csv. LLM responses are cached
under results/llm/ (validated against prompt, flights and model) and reused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flight_delay import llm_baseline  # noqa: E402
from flight_delay.baselines import (LogisticBaseline, departure_minutes, historical_frequency,  # noqa: E402
                                    weather_checklist_score)
from flight_delay.dataset import feature_columns  # noqa: E402
from flight_delay.evaluation import (brier_scores, choice_sets, choice_top1, daily_precision_at,  # noqa: E402
                                     day_bootstrap, load_eval_frame)

OUT = ROOT / "results"
ALERT_FRACTION = 0.05
TEST = "test"

ON_TIME = "A1 published on-time % (flight record)"
MAJOR = "A2 major-disruption frequency (flight record)"
EARLIEST = "A3 earliest departure"
CHECK = "A1 weather checklist, history tiebreak"
CHECK_PURE = "A1b weather checklist only (hash ties)"
LLM = "B zero-shot LLM (claude-sonnet-5)"
LR = "C logistic regression"
CLIM = "sanity: constant training rates"


def climatology(train):
    """Constant training-period rates: a sanity reference for Brier, not a baseline."""
    eligible = train.delay_class.notna() & train.delay_label_eligible.astype(bool)
    delay = train.loc[eligible, "delay_class"].value_counts(normalize=True).sort_index()
    rates = {"p_cancelled": float(train.is_cancelled.mean()), "p_delay_lt15": float(delay[0]),
             "p_delay_15_59": float(delay[1]), "p_delay_ge60": float(delay[2])}
    rates["p_disrupted"] = rates["p_cancelled"] + (1 - rates["p_cancelled"]) * rates["p_delay_ge60"]
    return rates


def constant_frame(index, rates):
    return pd.DataFrame({k: np.full(len(index), v) for k, v in rates.items()}, index=index)


def stable_hash(value, seed=718):
    return int(hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()[:12], 16)


def score_decisions(rows, horizon, cohort, methods, metric, reference, clustered=True):
    """methods: name -> (risk, tiebreak). Adds summary rows with day-clustered paired CIs."""
    units, new = {}, []
    for name, (risk, tiebreak) in methods.items():
        summary, units[name] = metric(risk, tiebreak)
        new.append({"horizon": horizon, "cohort": cohort, "method": name, **summary})
    if clustered:
        intervals = day_bootstrap(units, reference=reference)
        for row in new:
            row.update(intervals[row["method"]])
    rows.extend(new)


def score_brier(rows, horizon, cohort, frame, methods, extra=None):
    for name, probs in methods.items():
        rows.append({"horizon": horizon, "cohort": cohort, "method": name,
                     **brier_scores(frame, probs.loc[frame.index]), **(extra or {})})


def booking_methods(frame, freq, lr, llm=None):
    e = departure_minutes(frame).values
    methods = {
        ON_TIME: (freq.loc[frame.index, "p_not_on_time"], [(e, True)]),
        MAJOR: (freq.loc[frame.index, "p_disrupted"], [(e, True)]),
        EARLIEST: (e, [(freq.loc[frame.index, "p_disrupted"].values, True)]),
        LR: (lr.loc[frame.index, "p_disrupted"], [(e, True)]),
    }
    if llm is not None:
        methods[LLM] = (llm.loc[frame.index, "p_disrupted"], [(e, True)])
    return methods


def booking(args, rows):
    print("[booking] loading 2025 test + training sample", flush=True)
    test = load_eval_frame("booking", TEST)
    train = load_eval_frame("booking", "train", limit=args.train_rows)
    rows.append({"horizon": "booking", "cohort": "training sample", "method": "logistic regression training rows",
                 "flights": len(train), "first_date": str(train.flight_date.min().date()),
                 "last_date": str(train.flight_date.max().date()), "train_years": int(train.flight_date.dt.year.nunique())})
    freq = historical_frequency(test)
    lr = LogisticBaseline(weather=False).fit(train).predict(test)
    clim = constant_frame(test.index, climatology(train))

    for cohort, sets in [("test 2025, same departure period (primary)", choice_sets(test, by_period=True)),
                         ("test 2025, whole day", choice_sets(test))]:
        size = sets.groupby("choice_set").size()
        rows.append({"horizon": "booking", "cohort": cohort, "method": "choice-set size",
                     "choice_sets": len(size), "median_options": float(size.median()), "mean_options": float(size.mean())})
        score_decisions(rows, "booking", cohort, booking_methods(sets, freq, lr),
                        lambda risk, tb, s=sets: choice_top1(s, risk, tb), reference=ON_TIME)
    score_brier(rows, "booking", "test 2025, all flights", test, {MAJOR: freq, LR: lr, CLIM: clim})

    if args.skip_llm:
        return
    # LLM cohort: a hashed sample of whole-day choice sets with 2-8 options, one prompt per set.
    sets = choice_sets(test)
    size = sets.groupby("choice_set").flight_id.transform("size")
    key = sets.origin.astype(str) + sets.destination.astype(str) + sets.flight_date.astype(str)
    candidates = sets[size.le(8)].assign(_h=key[size.le(8)].map(stable_hash))
    chosen = candidates.drop_duplicates("choice_set").nsmallest(args.llm_sets, "_h").choice_set
    sample = sets[sets.choice_set.isin(chosen)].sort_values(["choice_set", "scheduled_departure_hhmm", "flight_id"])
    columns = feature_columns("booking")
    context = ("A traveler is choosing ONE of these nonstop flights on the same route and day and wants the one "
               "least likely to be cancelled or arrive 60+ minutes late. The prediction is made at booking, "
               "30 days before the travel date. Estimate probabilities for every option.")
    batches = [(f"set-{int(c)}", g) for c, g in sample.groupby("choice_set")]
    print(f"[booking] LLM: {len(batches)} choice sets, {len(sample)} flights", flush=True)
    preds, failures = llm_baseline.run_batches(batches, columns, context, OUT / "llm/booking", workers=args.workers)
    scored = sample[sample.choice_set.isin(sample.loc[preds.index, "choice_set"])].drop(columns="choice_set")
    extra = {"llm_failed_batches": len(failures), "llm_repaired_rows": int(preds.repaired.sum())}
    n_sets = scored.groupby(["origin", "destination", "flight_date"]).ngroups
    for cohort, sub in [(f"LLM sample of {n_sets} route-days, same departure period", choice_sets(scored, by_period=True)),
                        (f"LLM sample of {n_sets} route-days, whole day", choice_sets(scored))]:
        score_decisions(rows, "booking", cohort, booking_methods(sub, freq, lr, preds),
                        lambda risk, tb, s=sub: choice_top1(s, risk, tb), reference=ON_TIME)
    score_brier(rows, "booking", f"LLM sample of {n_sets} route-days, all options", scored,
                {LLM: preds, MAJOR: freq, LR: lr, CLIM: clim}, extra)


def travel_methods(frame, freq, lr, checklist, llm=None):
    methods = {
        CHECK: (checklist.loc[frame.index], [(freq.loc[frame.index, "p_disrupted"].values, False)]),
        CHECK_PURE: (checklist.loc[frame.index], None),
        ON_TIME: (freq.loc[frame.index, "p_not_on_time"], None),
        MAJOR: (freq.loc[frame.index, "p_disrupted"], None),
        LR: (lr.loc[frame.index, "p_disrupted"], None),
    }
    if llm is not None:
        methods[LLM] = (llm.loc[frame.index, "p_disrupted"], None)
    return methods


def travel_day(args, rows):
    print("[travel_day] loading 2025 test + training sample", flush=True)
    test = load_eval_frame("travel_day", TEST)
    train = load_eval_frame("travel_day", "train", limit=args.train_rows)
    freq = historical_frequency(test)
    lr = LogisticBaseline(weather=True).fit(train).predict(test)
    clim = constant_frame(test.index, climatology(train))
    checklist = weather_checklist_score(test)
    shares = checklist.clip(upper=3).value_counts(normalize=True).sort_index()
    rows.append({"horizon": "travel_day", "cohort": "test 2025", "method": "checklist score distribution",
                 **{f"share_score_{k}{'+' if k == 3 else ''}": float(v) for k, v in shares.items()}})
    score_decisions(rows, "travel_day", "test 2025, top 5% per day (primary)", travel_methods(test, freq, lr, checklist),
                    lambda risk, tb: daily_precision_at(test, risk, ALERT_FRACTION, tb), reference=CHECK)
    score_brier(rows, "travel_day", "test 2025, all flights", test, {MAJOR: freq, LR: lr, CLIM: clim})

    if args.skip_llm:
        return
    sample = test.loc[test.flight_id.map(stable_hash).nsmallest(args.llm_flights).index].sort_values("flight_id")
    columns = feature_columns("travel_day")
    context = ("These are independent flights (different routes and days). For each, the prediction is made "
               "two hours before its scheduled departure, when a traveler who already holds a ticket decides "
               "whether to make backup plans.")
    batches = [(f"batch-{i:03d}", sample.iloc[i:i + args.llm_batch]) for i in range(0, len(sample), args.llm_batch)]
    print(f"[travel_day] LLM: {len(batches)} batches, {len(sample)} flights", flush=True)
    preds, failures = llm_baseline.run_batches(batches, columns, context, OUT / "llm/travel_day", workers=args.workers)
    scored = sample.loc[preds.index].assign(_all="sample")
    extra = {"llm_failed_batches": len(failures), "llm_repaired_rows": int(preds.repaired.sum())}
    # A random sample has ~5 flights per day, so a per-day budget is not meaningful here;
    # every method is ranked over the pooled sample instead (same rule for all, no day CIs).
    score_decisions(rows, "travel_day", f"LLM sample of {len(scored)} flights, top 5% of sample",
                    travel_methods(scored, freq, lr, checklist, preds),
                    lambda risk, tb: daily_precision_at(scored, risk, ALERT_FRACTION, tb, group="_all"),
                    reference=CHECK, clustered=False)
    score_brier(rows, "travel_day", f"LLM sample of {len(scored)} flights", scored,
                {LLM: preds, MAJOR: freq, LR: lr, CLIM: clim}, extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--train-rows", type=int, default=1_000_000)
    parser.add_argument("--llm-sets", type=int, default=400)
    parser.add_argument("--llm-flights", type=int, default=2000)
    parser.add_argument("--llm-batch", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--horizon", choices=["booking", "travel_day", "both"], default="both")
    args = parser.parse_args()
    rows = []
    if args.horizon in ("booking", "both"):
        booking(args, rows)
    if args.horizon in ("travel_day", "both"):
        travel_day(args, rows)
    out = OUT / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    suffix = "" if args.horizon == "both" else f"_{args.horizon}"
    table.to_csv(out / f"metrics{suffix}.csv", index=False)
    meta = {"git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
            "data_release": "data-2026-09-19-v1", "args": vars(args)}
    for horizon in ["booking", "travel_day"]:
        path = OUT / "llm" / horizon
        if path.exists():
            meta[f"llm_{horizon}"] = {"model_requested": llm_baseline.MODEL, **llm_baseline.usage_summary(path)}
    (out / f"metrics{suffix}.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=2, default=float))
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(table.round(4).to_string())


if __name__ == "__main__":
    main()
