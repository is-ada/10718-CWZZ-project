"""Where does the ML model do better or worse than the baselines? Subgroups of the 2025 test folds.

    python scripts/analyze_ml.py --horizon booking
    python scripts/analyze_ml.py --horizon travel_day

Reads results/ml/predictions_{horizon}.parquet (written by `run_ml.py test`) and writes
results/ml/subgroups_{horizon}.csv and calibration_{horizon}.csv. Each subgroup row compares the
ML model with a reference baseline on the same flights, with a paired day-bootstrap interval.
Booking subgroups are attributes of the choice set; travel-day subgroups are attributes of the flight.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flight_delay import rolling  # noqa: E402
from flight_delay.evaluation import choice_sets, choice_top1, day_bootstrap  # noqa: E402

OUT = ROOT / "results/ml"
REFERENCES = {"booking": ["A1 published on-time %", "C logistic regression (baseline)", "A3 earliest departure"],
              "travel_day": ["A4 weather checklist, history ties", "C logistic regression (baseline)"]}


def period(hour):
    return pd.cut(hour.astype(float), [-1, 11, 16, 24], labels=["morning", "afternoon", "evening"]).astype(str)


def hub_and_endpoint(df):
    oc, dc = df.origin_is_core.astype(bool), df.destination_is_core.astype(bool)
    endpoint = np.where(oc & dc, "hub to hub", "hub and small airport")
    hub = np.where(oc, df.origin.astype(str), df.destination.astype(str))
    return endpoint, hub


def compare(units, groups, ml, refs, column):
    """units: method -> per-unit frame (flight_date, column, and the group columns)."""
    rows = []
    for gname, values in groups.items():
        for value in pd.unique(values):
            mask = values == value
            sub = {k: u[mask] for k, u in units.items()}
            n = int(mask.sum())
            if n < 200:
                continue
            ci = day_bootstrap({k: sub[k] for k in [ml, *refs]}, reference=None, column=column, n=1000)
            row = {"subgroup": gname, "value": value, "units": n, "ml": float(sub[ml][column].mean())}
            for r in refs:
                d = day_bootstrap({ml: sub[ml], r: sub[r]}, reference=r, column=column, n=1000)[ml]
                row.update({f"ref::{r}": float(sub[r][column].mean()), f"diff::{r}": row["ml"] - float(sub[r][column].mean()),
                            f"diff_lo::{r}": d["diff_ci_low"], f"diff_hi::{r}": d["diff_ci_high"]})
            row["ml_ci"] = f"[{ci[ml]['ci_low']:.4f}, {ci[ml]['ci_high']:.4f}]"
            rows.append(row)
    return pd.DataFrame(rows)


def booking(df, ml, refs):
    df = df.assign(departure_hour=df.departure_hour.astype(float))
    sets = choice_sets(df, by_period=True)
    picks = {}
    for m in [ml, *refs]:
        _, p = choice_top1(sets, sets[m])  # scores already include the departure-time tie-break
        picks[m] = p.set_index("choice_set").sort_index()
    index = picks[ml].index
    for m in picks:  # the same scored sets for every method (a pick with unknown outcome drops the set)
        index = index.intersection(picks[m].index)
    attrs = sets.groupby("choice_set").agg(
        size=("flight_id", "size"), carriers=("carrier", "nunique"), quarter=("quarter", "first"),
        hour=("departure_hour", "min"), thin=("history_flight_n_flights", lambda s: (s.fillna(0) < 20).any()),
        origin=("origin", "first"), destination=("destination", "first"),
        origin_is_core=("origin_is_core", "first"), destination_is_core=("destination_is_core", "first")).loc[index]
    endpoint, hub = hub_and_endpoint(attrs)
    groups = {"all": np.full(len(attrs), "all"), "quarter": attrs.quarter.to_numpy(),
              "departure period": period(attrs.hour).to_numpy(),
              "options in set": np.where(attrs["size"] >= 4, "4+", attrs["size"].astype(str)),
              "airlines in set": np.where(attrs.carriers > 1, "several airlines", "one airline"),
              "endpoint": endpoint, "hub": hub,
              "flight history": np.where(attrs.thin, "some option < 20 past flights", "all options >= 20")}
    units = {m: picks[m].loc[index].reset_index() for m in picks}
    return compare(units, groups, ml, refs, "disrupted")


def travel_day(df, ml, refs, rule):
    pos = df[df.disrupted.eq(1)].reset_index(drop=True)
    neg = df[df.disrupted.eq(0)].reset_index(drop=True)
    top = df.carrier.value_counts().index[:10]

    def groups_for(d):
        e, h = hub_and_endpoint(d)
        return {"all": np.full(len(d), "all"), "quarter": d.quarter.to_numpy(),
                "month": pd.to_datetime(d.flight_date).dt.month.astype(str).str.zfill(2).to_numpy(),
                "departure period": period(d.departure_hour).to_numpy(),
                "weather checklist": np.where(d.checklist >= 2, "2+ adverse", np.where(d.checklist == 1, "1 adverse", "calm")),
                "endpoint": e, "hub": h,
                "airline": np.where(d.carrier.isin(top), d.carrier.astype(str), "other"),
                "flight history": np.where(d.history_flight_n_flights.fillna(0) < 20, "< 20 past flights", ">= 20")}

    def warned(d, m):
        return d[["flight_date"]].assign(warned=(d[m] >= d[f"tau::{rule}::{m}"]).astype(float).values)

    rec = compare({m: warned(pos, m) for m in [ml, *refs]}, groups_for(pos), ml, refs, "warned")
    far = compare({m: warned(neg, m) for m in [ml, *refs]}, groups_for(neg), ml, refs, "warned")
    # model metric: threshold set within each quarter at a 5% false-alarm rate
    taus = {m: df[df.disrupted.eq(0)].groupby("quarter")[m].quantile(0.95, interpolation="higher") for m in [ml, *refs]}
    in_period = {m: pos[["flight_date"]].assign(warned=(pos[m] >= pos.quarter.map(taus[m])).astype(float).values)
                 for m in [ml, *refs]}
    g = groups_for(pos)
    model = compare(in_period, {"all": g["all"], "quarter": g["quarter"]}, ml, refs, "warned")
    return rec.assign(metric="recall"), far.assign(metric="false_alarm_rate"), model.assign(metric="recall_at_fpr5_in_period")


def calibration(df, ml):
    """Deciles of predicted P(disrupted): mean prediction vs observed rate, ML and the LR baseline."""
    rows = []
    known = df[df.disrupted.notna()]
    for m in [ml, "C logistic regression (baseline)"]:
        p = known[m].clip(0, 1)
        bins = pd.qcut(p.rank(method="first"), 10, labels=False)
        g = known.assign(p=p, bin=bins).groupby("bin").agg(mean_predicted=("p", "mean"), observed=("disrupted", "mean"),
                                                          flights=("p", "size"))
        rows.append(g.reset_index().assign(method=m))
    return pd.concat(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--horizon", choices=["booking", "travel_day"], required=True)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--rule", choices=["recent", "last_year_quarter", "last_year"])
    args = parser.parse_args()
    out_dir = args.out_dir
    df = pd.read_parquet(args.predictions or OUT / f"predictions_{args.horizon}.parquet")
    df = df[df.quarter.isin(rolling.TEST_QUARTERS)].reset_index(drop=True)
    ml = next(c for c in df.columns if c.startswith("ML: "))
    refs = REFERENCES[args.horizon]
    if args.horizon == "booking":
        out = booking(df, ml, refs)
    else:
        rule_file = OUT / f"threshold_rule_{args.horizon}.json"
        rule = args.rule or (json.loads(rule_file.read_text())["rule"] if rule_file.exists() else "recent")
        print(f"warning threshold rule: {rule}")
        out = pd.concat(travel_day(df, ml, refs, rule), ignore_index=True)
    out.to_csv(out_dir / f"subgroups_{args.horizon}.csv", index=False)
    calibration(df, ml).to_csv(out_dir / f"calibration_{args.horizon}.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 300)
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
