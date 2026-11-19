"""Part 3 pilot analysis: regret and label uptake from the participants' answers.

    python scripts/pilot_analyze.py [folder]   # default results/ml_v2/pilot; reads answers.csv there

answers.csv: participant, set, choice (A-D), reason (optional), one row per participant and set;
assignment.csv: participant, arm; post.csv (optional): participant, looked_up, knew, minutes, trust. All three
are written by scripts/pilot_collect.py from the web app's responses.
Prints per-participant and per-arm results and writes results.json. The p-value is the exact
two-sided randomization test over every 2:2 assignment of the four participants.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import pandas as pd

PILOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results/ml_v2/pilot"


def reference(sets, outcomes):
    """Mean regret per set of always taking the label, the on-time pick, the earliest flight, or a random option."""
    d = sets.merge(outcomes, on=["set", "option"])
    g = d.groupby("set")
    return {"label": float(d[d.ml_label].regret_minutes.mean()),
            "on_time_pick": float(d[d.on_time_pick].regret_minutes.mean()),
            "earliest": float(g.regret_minutes.first().mean()),
            "random": float(g.regret_minutes.mean().mean()),
            "sets_on_time_pct_equal": int(g.on_time_pct.nunique().eq(1).sum()),
            "sets_with_regret": int(g.regret_minutes.max().gt(0).sum()), "sets": int(g.ngroups)}


def main():
    sets, outcomes = pd.read_csv(PILOT / "sets.csv"), pd.read_csv(PILOT / "outcomes.csv")
    out = {"reference": reference(sets, outcomes)}
    path = PILOT / "answers.csv"
    if path.exists():
        arms = pd.read_csv(PILOT / "assignment.csv").set_index("participant").arm
        a = pd.read_csv(path, dtype={"choice": str})
        a["choice"] = a.choice.str.strip().str.upper()
        a = a.merge(sets[["set", "option", "ml_label"]], left_on=["set", "choice"], right_on=["set", "option"],
                    how="left", validate="many_to_one")
        a = a.merge(outcomes[["set", "option", "regret_minutes"]], on=["set", "option"], how="left")
        missing = a.regret_minutes.isna().sum()
        a["arm"] = a.participant.map(arms)
        per = a.groupby("participant").agg(arm=("arm", "first"), choices=("regret_minutes", "count"),
                                           regret=("regret_minutes", "mean"), took_label=("ml_label", "mean"))
        out.update({"answered_choices": int(a.regret_minutes.notna().sum()), "unmatched_answers": int(missing),
                    "participants": per.reset_index().to_dict("records")})
        if set(per.index) == set(arms.index) and set(arms) == {"ml", "control"}:
            means = per.groupby("arm").regret.mean()
            diff = means["ml"] - means["control"]
            n_ml = int((arms == "ml").sum())
            stats = []
            for ml in itertools.combinations(per.index, n_ml):
                mask = per.index.isin(ml)
                stats.append(per.regret[mask].mean() - per.regret[~mask].mean())
            p = sum(abs(s) >= abs(diff) - 1e-9 for s in stats) / len(stats)
            out.update({"regret_ml": float(means["ml"]), "regret_control": float(means["control"]),
                        "difference": float(diff), "exact_p_two_sided": p,
                        "uptake_ml": float(a[a.arm == "ml"].ml_label.mean()),
                        "would_be_label_control": float(a[a.arm == "control"].ml_label.mean())})
        else:
            out["note"] = f"incomplete: answers from {sorted(per.index)} of {sorted(arms.index)}; no arm comparison"
        print(per.to_string())
    post = PILOT / "post.csv"
    if post.exists():
        p = pd.read_csv(post)
        out["post"] = p.astype(object).where(p.notna(), None).to_dict("records")
    (PILOT / "results.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "participants"}, indent=2, default=str))


if __name__ == "__main__":
    main()
