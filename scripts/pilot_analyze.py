"""Part 3 pilot analysis: regret and label uptake from the participants' answers.

    python scripts/pilot_analyze.py [folder] [--one-block]   # default results/ml_v2/pilot; reads answers.csv

answers.csv: participant, set, choice (A-D), reason (optional), one row per participant and set;
assignment.csv: participant, arm; post.csv (optional): participant, looked_up, knew, minutes, trust. All three
are written by scripts/pilot_collect.py from the web app's responses.
Prints per-participant and per-arm results and writes results.json. The p-value is the two-sided
randomization test that re-draws the assignment as the web app did: within each block of four slots
(exact over every arrangement when there are at most 200,000, else 100,000 random ones). --one-block treats
everyone who answered as one block (the four-person pilot as reported: 6 possible assignments).
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ARGS = [a for a in sys.argv[1:] if a != "--one-block"]
ONE_BLOCK = "--one-block" in sys.argv[1:]
PILOT = Path(ARGS[0]) if ARGS else Path(__file__).resolve().parents[1] / "results/ml_v2/pilot"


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


def block_of(participants, arms_frame):
    """Block of four slots each participant was assigned in (one block if slots are unknown)."""
    if ONE_BLOCK or "slot" not in arms_frame:
        return pd.Series(0, index=participants)
    return ((arms_frame.loc[participants, "slot"].astype(int) - 1) // 4).set_axis(participants)


def randomization_p(regret, is_ml, block, observed, exact_limit=200_000, draws=100_000, seed=718):
    """Share of within-block re-assignments whose ML-minus-control difference is at least as large."""
    groups = [(np.flatnonzero(block.values == b), int(is_ml.values[block.values == b].sum())) for b in block.unique()]
    total = math.prod(math.comb(len(idx), m) for idx, m in groups)
    y = regret.to_numpy(float)

    def stat(mask):
        return y[mask].mean() - y[~mask].mean()

    stats = []
    if total <= exact_limit:
        for combo in itertools.product(*[itertools.combinations(idx, m) for idx, m in groups]):
            mask = np.zeros(len(y), bool)
            for c in combo:
                mask[list(c)] = True
            stats.append(stat(mask))
    else:
        rng = np.random.default_rng(seed)
        for _ in range(draws):
            mask = np.zeros(len(y), bool)
            for idx, m in groups:
                mask[rng.choice(idx, m, replace=False)] = True
            stats.append(stat(mask))
    stats = np.asarray(stats)
    return float(np.mean(np.abs(stats) >= abs(observed) - 1e-9)), int(len(stats))


def main():
    sets, outcomes = pd.read_csv(PILOT / "sets.csv"), pd.read_csv(PILOT / "outcomes.csv")
    out = {"reference": reference(sets, outcomes)}
    path = PILOT / "answers.csv"
    if path.exists():
        arms_frame = pd.read_csv(PILOT / "assignment.csv").set_index("participant")
        arms = arms_frame.arm
        a = pd.read_csv(path, dtype={"choice": str})
        a["choice"] = a.choice.str.strip().str.upper()
        a = a.merge(sets[["set", "option", "ml_label"]], left_on=["set", "choice"], right_on=["set", "option"],
                    how="left", validate="many_to_one")
        outcomes = outcomes.assign(disrupted=outcomes.cancelled | outcomes.diverted
                                   | outcomes.arrival_delay_minutes.ge(60))  # Part 2's disruption
        a = a.merge(outcomes[["set", "option", "regret_minutes", "disrupted"]], on=["set", "option"], how="left")
        missing = a.regret_minutes.isna().sum()
        a["arm"] = a.participant.map(arms)
        per = a.groupby("participant").agg(arm=("arm", "first"), choices=("regret_minutes", "count"),
                                           regret=("regret_minutes", "mean"), took_label=("ml_label", "mean"))
        out.update({"answered_choices": int(a.regret_minutes.notna().sum()), "unmatched_answers": int(missing),
                    "participants": per.reset_index().to_dict("records")})
        if set(per.index) == set(arms.index) and set(arms) == {"ml", "control"}:
            means = per.groupby("arm").regret.mean()
            diff = means["ml"] - means["control"]
            p, n_draws = randomization_p(per.regret, per.arm == "ml", block_of(per.index, arms_frame), diff)
            out.update({"regret_ml": float(means["ml"]), "regret_control": float(means["control"]),
                        "difference": float(diff), "randomization_p_two_sided": p, "assignments_compared": n_draws,
                        "uptake_ml": float(a[a.arm == "ml"].ml_label.mean()),
                        "would_be_label_control": float(a[a.arm == "control"].ml_label.mean()),
                        "choices_by_arm": a.groupby("arm").regret_minutes.count().astype(int).to_dict(),
                        "labeled_chosen_by_arm": a.groupby("arm").ml_label.sum().astype(int).to_dict(),
                        "disrupted_chosen_by_arm": a.groupby("arm").disrupted.sum().astype(int).to_dict()})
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
