"""LaTeX table rows for the revision report, generated from results/ml_v2 (no hand-copied numbers).

    python scripts/report_tables.py [--root results/ml_v2] > results/ml_v2/report/tables.tex
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHORT = {
    "C logistic regression (baseline)": "logistic baseline",
    "Cm logistic regression, expected minutes (baseline)": "logistic baseline (minutes)",
    "A1 published on-time %": "on-time \\%",
    "A2 major-disruption frequency": "disruption frequency",
    "A3 earliest departure": "earliest departure",
    "A4 weather checklist, history ties": "weather checklist",
    "A4b weather checklist, hash ties": "weather checklist (hash ties)",
    "A5 historical average delay": "historical avg.\\ delay",
    "Cm logistic regression, expected minutes": "logistic (minutes)",
    "S schedule (assume on time)": "schedule",
    "K constant (training mean)": "constant",
    "C1 linear median regression (baseline)": "linear median",
    "logistic C=0.01": "Logistic",
    "linear regression, all features": "Ridge",
    "linear median regression, all features": "Linear median",
}


def short(name):
    if " / " in name:  # different picks across the year's test quarters
        return ", ".join(short(n) for n in name.split(" / "))
    if name in SHORT:
        return SHORT[name]
    name = name.replace("lightgbm tweedie", "LGBM Tweedie").replace("lightgbm", "LGBM")
    return name.replace("default params", "default").replace("random forest", "RF").replace("_", "\\_")


def ci(lo, hi, scale, digits):
    return f"[{lo * scale:+.{digits}f}, {hi * scale:+.{digits}f}]"


def frame_rows(root, h):
    f = pd.read_csv(root / f"frames_{h}.csv", dtype={"frame": str})
    lines = []
    for frame, g in f.groupby("frame", sort=False):
        best = g[g.reference.eq("best baseline (selected)")].set_index("role")
        prac = g[g.reference.eq("current practice")].set_index("role")
        ml, bb = best.loc["ML (selected)"], best.loc["best baseline (selected)"]
        cp = prac.loc["ML (selected)"]
        label = frame.replace("H1", "\\,H1") + ("$^\\dagger$" if frame == "2022" else "")
        if h == "travel_day":
            label += f" ({best.loc['ML (selected)'].threshold_rule.replace('_', ' ')})"
        if h == "travel_day":
            rule = ml.threshold_rule
            pre = {"recent": "", "last_year_quarter": "last_year_quarter_", "last_year": "last_year_"}[rule]
            lines.append(
                f"{label} & {short(ml.method)} & {ml.in_period_value * 100:.1f} & {bb.in_period_value * 100:.1f} & "
                f"{(ml.in_period_value - bb.in_period_value) * 100:+.1f} {ci(ml.in_period_diff_ci_low, ml.in_period_diff_ci_high, 100, 1)} & "
                f"{ml[pre + 'value'] * 100:.1f} & {bb[pre + 'value'] * 100:.1f} & "
                f"{(ml[pre + 'value'] - bb[pre + 'value']) * 100:+.1f} {ci(ml[pre + 'diff_ci_low'], ml[pre + 'diff_ci_high'], 100, 1)} & "
                f"{ml.far_min * 100:.1f}--{ml.far_max * 100:.1f} / {bb.far_min * 100:.1f}--{bb.far_max * 100:.1f} \\\\")
        else:
            lines.append(
                f"{label} & {short(ml.method)} & {ml.minutes_regret_value:.2f} & {short(bb.method)} {bb.minutes_regret_value:.2f} & "
                f"{ml.minutes_regret_value - bb.minutes_regret_value:+.2f} {ci(ml.minutes_regret_diff_ci_low, ml.minutes_regret_diff_ci_high, 1, 2)} & "
                f"{ml.minutes_regret_value - best.loc['current practice'].minutes_regret_value:+.2f} "
                f"{ci(cp.minutes_regret_diff_ci_low, cp.minutes_regret_diff_ci_high, 1, 2)} & "
                f"{ml.binary_regret_value * 100:.2f} / {bb.binary_regret_value * 100:.2f} \\\\")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "results/ml_v2")
    parser.add_argument("--concise", action="store_true", help="rows of the combined concise results table")
    args = parser.parse_args()
    if args.concise:
        print("\n".join(concise_rows(args.root)))
        return
    for h in ["travel_day", "booking"]:
        print(f"% frames {h}")
        print("\n".join(frame_rows(args.root, h)))
        rules = pd.read_csv(args.root / f"audition_rules_{h}.csv", dtype={"frame": str})
        rules = rules[rules.frame != "deploy"]
        print(f"% audition rules {h}: mean audition regret over frames (clean frames 2023-2026H1)")
        clean = rules[rules.frame.isin(["2023", "2024", "2025", "2026H1"])]
        for rule, g in clean.groupby("rule"):
            print(f"%   {rule}: mean regret {g.audition_regret.mean():.4f}, chosen {list(g.chosen)}")
        final = json.loads((args.root / f"final_{h}.json").read_text())
        print(f"% deploy choice {h}: {final['name']} best baseline {final['best_baseline']} threshold {final.get('threshold_rule')}")



def concise_rows(root, travel_metric="mae"):
    """Rows of the combined results table in docs/ml_revision/part1.tex: booking minutes regret and
    travel-day RMSE of the delay estimate, per test year."""
    b = pd.read_csv(root / "frames_booking.csv", dtype={"frame": str})
    t = pd.read_csv(root / "travel_minutes" / f"frames_{travel_metric}.csv", dtype={"frame": str})
    lines = []
    for frame in ["2022", "2023", "2024", "2025", "2026H1"]:
        bb = b[(b.frame == frame) & b.reference.eq("best baseline (selected)")].set_index("role")
        bp = b[(b.frame == frame) & b.reference.eq("current practice")].set_index("role")
        tb = t[(t.frame == frame) & t.reference.eq("best baseline (selected)")].set_index("role")
        tp = t[(t.frame == frame) & t.reference.eq("current practice")].set_index("role")
        if bb.empty or tb.empty:
            continue
        m, base = bb.loc["ML (selected)"], bb.loc["best baseline (selected)"]
        dm = lambda v: f"{v:+.2f}".replace("-", "$-$")
        dci = lambda lo, hi, d=2: f"[{dm(lo) if d == 2 else f'{lo:+.1f}'.replace('-', '$-$')}, {dm(hi) if d == 2 else f'{hi:+.1f}'.replace('-', '$-$')}]"
        tm, tbase = tb.loc["ML (selected)"], tb.loc["best baseline (selected)"]
        tcp = tp.loc["ML (selected)"]
        label = frame.replace("H1", "\\,H1") + ("$^\\dagger$" if frame == "2022" else "")
        d1 = lambda v: f"{v:+.1f}".replace("-", "$-$")
        lines.append(
            f"{label} & {short(m.method)} & {m.minutes_regret_value:.2f} & {base.minutes_regret_value:.2f} & "
            f"{dm(m.minutes_regret_value - base.minutes_regret_value)} {dci(m.minutes_regret_diff_ci_low, m.minutes_regret_diff_ci_high)} & "
            f"{dm(m.minutes_regret_value - bb.loc['current practice'].minutes_regret_value)} "
            f"{dci(bp.loc['ML (selected)'].minutes_regret_diff_ci_low, bp.loc['ML (selected)'].minutes_regret_diff_ci_high)} & "
            f"{short(tm.method)} & {tm[travel_metric]:.2f} & {tbase[travel_metric]:.2f} & "
            f"{dm(tm[travel_metric + '_diff'])} [{dm(tm[travel_metric + '_diff_ci_low'])}, {dm(tm[travel_metric + '_diff_ci_high'])}] & "
            f"{dm(tcp[travel_metric + '_diff'])} [{dm(tcp[travel_metric + '_diff_ci_low'])}, {dm(tcp[travel_metric + '_diff_ci_high'])}] \\\\"
            f"  % travel best baseline: {tbase.method}; booking best baseline: {base.method}")
    return lines



SUBGROUP_ROWS = [
    ("estimate", "model estimates a delay", "Estimates a delay"),
    ("estimate", "model estimates on time", "Estimates on time"),
    ("weather", "adverse weather at origin or destination", "Adverse weather"),
    ("weather", "no adverse weather", "No adverse weather"),
    ("network", "7+ hubs with adverse weather (3 h)", "7+ hubs adverse"),
    ("network", "0-2 hubs", "0--2 hubs adverse"),
    ("departure", "evening", "Evening (17:00+)"),
    ("departure", "morning", "Morning (before 12:00)"),
    ("season", "winter", "Winter (Dec--Feb)"),
    ("season", "summer", "Summer (Jun--Aug)"),
]


def subgroup_rows(root):
    """Rows of the travel-day subgroup table (results/ml_v2/travel_minutes/subgroups_mae.csv)."""
    s = pd.read_csv(root / "travel_minutes" / "subgroups_mae.csv").set_index(["group", "level"])
    m = lambda v, d=1: f"{v:+.{d}f}".replace("-", "$-$")
    lines = []
    for group, level, label in SUBGROUP_ROWS:
        r = s.loc[(group, level)]
        d = 2 if abs(r.diff_vs_schedule) < 0.5 or abs(r.diff_vs_baseline) < 0.5 else 1
        vs_schedule = ("$\\approx$0 (same)" if abs(r.diff_vs_schedule) < 0.005 else
                       f"{m(r.diff_vs_schedule, d)} [{m(r.diff_vs_schedule_ci_low, d)}, {m(r.diff_vs_schedule_ci_high, d)}]")
        lines.append(
            f"{label} & {r.share * 100:.0f} & {r.mae_ml:.1f} & {r.mae_schedule:.1f} & {vs_schedule} & "
            f"{m(r.diff_vs_baseline, d)} [{m(r.diff_vs_baseline_ci_low, d)}, {m(r.diff_vs_baseline_ci_high, d)}] \\\\")
    return lines


if __name__ == "__main__":
    import sys
    if "--subgroups" in sys.argv:
        print("\n".join(subgroup_rows(ROOT / "results/ml_v2")))
    else:
        main()
