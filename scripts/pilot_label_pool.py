"""Part 3 pilot: how good is the label on the whole pool the six sets were drawn from?

    python scripts/pilot_label_pool.py            # -> results/ml_v2/pilot/label_pool.json (about 10 minutes)

For every eligible set of 2024Q1-2026Q2 (pilot_build.eligible: 2-4 options, all outcomes known, an own on-time
record for every option, 15+ minutes of regret), refits the booking model per quarter exactly as pilot_build
does and compares the mean regret per set of: the label (lowest p_ml), the on-time pick (highest own on-time
rate), and a random choice (the set's mean regret); ties go to the earlier departure, as in pilot_build.
Also: two-option sets by the predicted gap |p_A - p_B|, the pilot sets' gaps, and how often six sets drawn at
random from the pool make the label look at least as bad as the pilot's six. Per-quarter frames are cached in
results/ml_v2/pilot/label_pool_cache/ (gitignored).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pilot_build", ROOT / "scripts" / "pilot_build.py")
PB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PB)
PILOT = ROOT / "results/ml_v2/pilot"
CACHE = PILOT / "label_pool_cache"
GAP_BINS = [0, 0.005, 0.01, 0.02, 0.05, np.inf]
GAP_NAMES = ["<0.005", "0.005-0.01", "0.01-0.02", "0.02-0.05", ">=0.05"]


def quarter_frame(quarter):
    path = CACHE / f"{quarter}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    flights, _ = PB.eligible(quarter)
    df = PB.labeled(flights)  # same refit and p_ml as the pilot's labels
    keep = ["set_key", "quarter", "flight_id", "flight_date", "origin", "destination", "carrier", "flight_number",
            "dep", "on_time", "minutes", "p_ml"]
    df = df[keep].reset_index(drop=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def pick(df, col, ascending):
    order = df.sort_values(["set_key", col, "dep", "flight_id"], ascending=[True, ascending, True, True])
    return order.groupby("set_key").head(1).set_index("set_key")


def main():
    df = pd.concat([quarter_frame(q) for q in PB.QUARTERS], ignore_index=True)
    df["regret"] = df.minutes - df.groupby("set_key").minutes.transform("min")
    g = df.groupby("set_key")
    label, on_time = pick(df, "p_ml", True), pick(df, "on_time", False)
    S = pd.DataFrame({"quarter": g.quarter.first(), "options": g.size(), "random": g.regret.mean(),
                      "label": label.regret, "on_time": on_time.regret,
                      "disagree": label.flight_id != on_time.flight_id})
    mean = lambda x: round(float(x.mean()), 2)
    out = {"sets": int(len(S)), "quarters": PB.QUARTERS,
           "regret": {"label": mean(S.label), "on_time_pick": mean(S.on_time), "random": mean(S.random)},
           "label_best_share": round(float(S.label.eq(0).mean()), 3),
           "disagree": {"share": round(float(S.disagree.mean()), 3), "label": mean(S.label[S.disagree]),
                        "on_time_pick": mean(S.on_time[S.disagree]), "random": mean(S.random[S.disagree])},
           "by_quarter": {q: {"label": mean(x.label), "on_time_pick": mean(x.on_time), "random": mean(x.random)}
                          for q, x in S.groupby("quarter")}}
    two = df[df.set_key.isin(S.index[S.options == 2])]
    gap = two.groupby("set_key").p_ml.agg(lambda p: abs(p.iloc[0] - p.iloc[1]))
    T = S.loc[gap.index].assign(gap=gap, bin=pd.cut(gap, GAP_BINS, right=False, labels=GAP_NAMES))
    out["two_option_sets"] = int(len(T))
    out["by_gap"] = [{"gap": str(b), "sets": int(len(x)), "share": round(len(x) / len(T), 3),
                      "label": mean(x.label), "on_time_pick": mean(x.on_time), "random": mean(x.random),
                      "label_best_share": round(float(x.label.eq(0).mean()), 3)}
                     for b, x in T.groupby("bin", observed=False)]
    shown = pd.read_csv(PILOT / "sets.csv")
    out["pilot_gaps"] = {int(s): round(float(abs(x.p_ml.iloc[0] - x.p_ml.iloc[1])), 4) for s, x in shown.groupby("set")}
    ref = json.loads((PILOT / "results.json").read_text())["reference"]
    idx = np.random.default_rng(6).integers(0, len(S), size=(200_000, 6))
    out["six_set_draws"] = {"draws": 200_000, "pilot_label": round(ref["label"], 2),
                            "share_label_at_least_pilot": round(float((S.label.to_numpy()[idx].mean(1)
                                                                       >= ref["label"]).mean()), 3)}
    (PILOT / "label_pool.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "by_quarter"}, indent=1))


if __name__ == "__main__":
    main()
