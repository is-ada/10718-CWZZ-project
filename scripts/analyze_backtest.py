"""Figures and summary tables for the revised evaluation (results/ml_v2, from scripts/run_backtest.sh).

    python scripts/analyze_backtest.py                      # -> results/ml_v2/report/, docs/ml_revision/figures/

Everything here is read from the matrix/audition outputs; nothing is refit. The binary-vs-regression
comparison applies the same selection rule (equal-weight mean over the quarters published when each
test quarter's model is built) separately inside the binary and the Tweedie pools, then compares the
two pools' picks over each test year with paired day-bootstrap intervals.
"""
from __future__ import annotations

import argparse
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
rolling = R.rolling

CLEAN_FRAMES = ["2023", "2024", "2025", "2026H1"]  # 2022 is supplementary (screening look-ahead)


def load(root, h):
    out = {"matrix": pd.read_csv(root / f"matrix_{h}.csv"),
           "cand": json.loads((root / f"candidates_{h}.json").read_text())}
    for name in ["frames", "audition_rules", "screening"]:
        path = root / f"{name}_{h}.csv"
        out[name] = pd.read_csv(path) if path.exists() else None
    final = root / f"final_{h}.json"
    out["final"] = json.loads(final.read_text()) if final.exists() else None
    return out


def head_comparison(root, h, d):
    """Binary vs Tweedie pools, each selected per test quarter by the primary rule, compared on every test year."""
    key, lower = R.REVISED_OBJECTIVE[h]
    M = d["matrix"].pivot_table(index="method", columns="period", values=key, aggfunc="first")
    loss = M if lower else -M
    ref = d["cand"].get("reference_only")
    pools = {"binary": [n for n in d["cand"]["candidates"] if n.startswith("lightgbm trial") and n != ref]
             + ["lightgbm default params"],
             "tweedie": [n for n in d["cand"]["candidates"] if n.startswith("lightgbm tweedie")]}
    rows = []
    for frame, test_q in rolling.FRAMES.items():
        sel = sorted(set().union(*[R.labeled_by(h, q) for q in test_q]))
        if not set(sel + test_q) <= set(M.columns) or not all(pools.values()):
            continue
        picks = {k: R.quarter_picks(loss, v, test_q, h) for k, v in pools.items()}  # one choice per quarter
        units = R.pick_units(root / "matrix" / h, picks, test_q)
        p = R.pooled(units, h, "binary").set_index("method")
        col = "minutes_regret_" if h == "booking" else "in_period_"
        rows.append({"frame": frame, "binary_pick": R.describe_picks(picks["binary"])[1],
                     "tweedie_pick": R.describe_picks(picks["tweedie"])[1],
                     "binary": p.loc["binary", col + "value"], "tweedie": p.loc["tweedie", col + "value"],
                     "diff": p.loc["tweedie", col + "value"] - p.loc["binary", col + "value"],
                     "diff_ci_low": p.loc["tweedie", col + "diff_ci_low"], "diff_ci_high": p.loc["tweedie", col + "diff_ci_high"],
                     **({"binary_disruption": p.loc["binary", "value"], "tweedie_disruption": p.loc["tweedie", "value"],
                         "disruption_diff_ci_low": p.loc["tweedie", "diff_ci_low"],
                         "disruption_diff_ci_high": p.loc["tweedie", "diff_ci_high"]} if h == "booking" else {})})
    return pd.DataFrame(rows)


def diagnostics(d, h):
    m = d["matrix"]
    ml = list(d["cand"]["candidates"])
    t = m[m.method.isin(ml) & m.trees.notna()]
    trees = t.groupby("method").trees.agg(["min", "median", lambda s: int((s < 20).sum())])
    trees.columns = ["min_trees", "median_trees", "quarters_under_20_trees"]
    return trees


def fig_timeline(path, figsize=(7.0, 2.3)):
    import matplotlib.pyplot as plt
    q_all = rolling.MATRIX_QUARTERS
    x = {q: i for i, q in enumerate(q_all)}
    fig, ax = plt.subplots(figsize=figsize)
    frames = list(rolling.FRAMES.items())
    for row, (frame, test_q) in enumerate(frames):
        y = len(frames) - row
        for h, dy, alpha in [("travel_day", 0.13, 0.9), ("booking", -0.13, 0.55)]:
            sel = R.labeled_by(h, test_q[0])
            ax.barh([y + dy] * len(sel), 0.9, left=[x[q] for q in sel], height=0.22, color="#4C78A8", alpha=alpha)
        ax.barh([y] * len(test_q), 0.9, left=[x[q] for q in test_q], height=0.5, color="#F58518")
        ax.text(-0.6, y, f"test {frame}" + (" (suppl.)" if frame == "2022" else ""), ha="right", va="center", fontsize=7)
    c0, c1 = x[rolling.COVID_QUARTERS[0]], x[rolling.COVID_QUARTERS[-1]] + 1
    ax.axvspan(c0 - 0.05, c1 - 0.05, color="0.85", zorder=0)
    ax.text(c0 + 0.2, len(frames) + 0.75, "COVID: reported only", ha="left", fontsize=6.5, color="0.3")
    for q in rolling.SCREEN_QUARTERS:
        ax.plot(x[q] + 0.45, len(frames) + 0.45, marker="v", color="#54A24B", ms=5)
    ax.text(x[rolling.SCREEN_QUARTERS[-1]] + 1.0, len(frames) + 0.45, "stage-1 screening", fontsize=6.5, color="#54A24B",
            va="center")
    ticks = [i for i, q in enumerate(q_all) if q.endswith("Q1")]
    ax.set_xticks(ticks, [q_all[i][:4] for i in ticks], fontsize=7)
    ax.set_yticks([])
    ax.set_xlim(-0.2, len(q_all))
    ax.set_ylim(0.4, len(frames) + 1.1)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#4C78A8", alpha=0.9, label="selection quarters (travel day, upper)"),
                       Patch(color="#4C78A8", alpha=0.55, label="selection quarters (booking, lower)"),
                       Patch(color="#F58518", label="test year")], fontsize=6, loc="lower left", frameon=False,
              ncol=3 if figsize[0] > 6 else 2, bbox_to_anchor=(0.0, -0.42 if figsize[0] > 6 else -0.5))
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_over_time(data, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 3.9), sharex=True)
    q_all = rolling.MATRIX_QUARTERS
    x = {q: i for i, q in enumerate(q_all)}
    for ax, h in zip(axes, ["travel_day", "booking"]):
        d = data[h]
        m = d["matrix"]
        if h == "travel_day":
            v = m.pivot_table(index="method", columns="period", values="recall_at_fpr5_in_period", aggfunc="first") * 100
            ylabel = "Travel day: recall at 5%\nfalse alarms (%)"
        else:  # share of the random-pick minutes regret removed, comparable across seasons
            r = m.pivot_table(index="method", columns="period", values="minutes_regret", aggfunc="first")
            u = m.pivot_table(index="method", columns="period", values="uninformed_minutes_regret", aggfunc="first")
            v = (1 - r / u) * 100
            ylabel = "Booking: minutes regret\nremoved vs random pick (%)"
        final = d["final"]["name"] if d["final"] else None
        tweedie = [n for n in d["cand"]["candidates"] if n.startswith("lightgbm tweedie")]
        lines = [(final, f"ML selected ({final})", "#E45756", "-")]
        if tweedie and tweedie[0] != final:
            best_t = v.loc[tweedie].mean(axis=1).idxmax()
            lines.append((best_t, f"Tweedie ({best_t})", "#B279A2", "-"))
        lines += [("C logistic regression (baseline)", "logistic-regression baseline", "#4C78A8", "--"),
                  (R.CURRENT_PRACTICE[h], "current practice (" + R.CURRENT_PRACTICE[h].split(" ", 1)[1] + ")", "0.4", ":")]
        for name, label, color, style in lines:
            if name is None or name not in v.index:
                continue
            s = v.loc[name].reindex(q_all)
            ax.plot([x[q] for q in q_all], s.values, style, color=color, lw=1.4, marker="o", ms=2.2, label=label)
        c0, c1 = x[rolling.COVID_QUARTERS[0]], x[rolling.COVID_QUARTERS[-1]]
        ax.axvspan(c0 - 0.5, c1 + 0.5, color="0.9", zorder=0)
        ax.set_ylabel(ylabel, fontsize=7.5)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", color="0.92")
        ax.legend(fontsize=6.3, frameon=False, loc="upper left", ncol=2)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    ticks = [i for i, q in enumerate(q_all) if q.endswith("Q1")]
    axes[1].set_xticks(ticks, [q_all[i][:4] for i in ticks])
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "results/ml_v2")
    parser.add_argument("--figures", type=Path, default=ROOT / "docs/ml_revision/figures")
    args = parser.parse_args()
    out = args.root / "report"
    out.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    data = {h: load(args.root, h) for h in ["travel_day", "booking"]}
    for h, d in data.items():
        head_comparison(args.root, h, d).to_csv(out / f"heads_{h}.csv", index=False)
        diagnostics(d, h).to_csv(out / f"trees_{h}.csv")
        if d["screening"] is not None:
            s = d["screening"]
            key, lower = R.REVISED_OBJECTIVE[h]
            mean = s.groupby("method")[key].mean().sort_values(ascending=lower)
            mean.to_csv(out / f"screening_rank_{h}.csv")
    fig_timeline(args.figures / "frames.pdf")
    fig_timeline(args.figures / "frames_column.pdf", figsize=(4.6, 2.6))
    fig_train_val_test(args.figures / "train_val_test.pdf")
    fig_over_time(data, args.figures / "over_time.pdf")
    print("wrote", out, args.figures)



def fig_train_val_test(path):
    """Protocol figure: validation/test roles of the scored quarters and how each quarterly model is built
    (scripts/fig_protocol.py)."""
    import fig_protocol
    fig_protocol.draw(path)


if __name__ == "__main__":
    main()
