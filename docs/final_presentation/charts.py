"""Charts for the final presentation (PNG, sized for the slides).

    python docs/final_presentation/charts.py     # -> docs/final_presentation/figures/

Booking gains by test year: results/ml_v2/frames_booking.csv (Part 1, Table 4).
Travel day by subgroup: results/ml_v2/travel_minutes/subgroups_mae.csv (Part 1, travel-day subgroup table).
Module 2, frozen vs. retrained: results/ml_v2/temporal/frozen_vs_retrained.csv (scripts/temporal_frozen.py).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
BLUE, BLUE_LIGHT, ORANGE = "#2a78d6", "#86b6ef", "#eb6834"
INK, MUTED, GRID, ZERO, GRAY = "#1f2937", "#5b6472", "#e3e6ea", "#9aa1ab", "#b9bfc7"
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 13,
                     "axes.edgecolor": ZERO, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
                     "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False})


def save(fig, name):
    """Opaque RGB on white: some importers draw a transparent PNG on gray."""
    from PIL import Image
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    Image.open(OUT / name).convert("RGB").save(OUT / name)


def booking_gains():
    f = pd.read_csv(ROOT / "results/ml_v2/frames_booking.csv", dtype={"frame": str})
    years = ["2023", "2024", "2025", "2026H1"]
    out = {}
    for ref, role in [("on_time", "current practice"), ("logistic", "best baseline (selected)")]:
        ml = f[(f.role == "ML (selected)") & (f.reference == role)].set_index("frame").loc[years]
        base = f[f.role == role].drop_duplicates("frame").set_index("frame").loc[years]
        saved = base.minutes_regret_value - ml.minutes_regret_value
        out[ref] = (saved.to_numpy(), -ml.minutes_regret_diff_ci_high.to_numpy(), -ml.minutes_regret_diff_ci_low.to_numpy())
    fig, ax = plt.subplots(figsize=(7.0, 4.3), dpi=250)
    x, w = np.arange(len(years)), 0.36
    for i, (ref, label, color) in enumerate([("on_time", "vs. highest on-time rate (what travelers use today)", BLUE),
                                             ("logistic", "vs. logistic regression (best baseline)", BLUE_LIGHT)]):
        v, lo, hi = out[ref]
        xs = x + (i - 0.5) * (w + 0.03)
        ax.bar(xs, v, w, color=color, label=label, zorder=2)
        ax.errorbar(xs, v, yerr=[v - lo, hi - v], fmt="none", ecolor=INK, elinewidth=1.1, capsize=3, zorder=3)
        for xi, vi, h in zip(xs, v, hi):
            ax.text(xi, h + 0.04, f"{vi:.2f}", ha="center", va="bottom", fontsize=12, color=INK)
    ax.set_xticks(x, ["2023", "2024", "2025", "2026 H1"], fontsize=13, color=INK)
    ax.set_ylabel("Minutes saved per trip")
    ax.set_ylim(0, 2.5)
    ax.set_yticks(np.arange(0, 2.01, 0.25))
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.legend(loc="upper left", fontsize=12, handlelength=1.2, borderaxespad=0.2)
    fig.tight_layout(pad=0.4)
    save(fig, "booking_gains.png")
    return out


def travel_day():
    """Minutes closer to the actual delay than the schedule (assume on time), by pre-departure subgroup, 2023-2026 H1."""
    d = pd.read_csv(ROOT / "results/ml_v2/travel_minutes/subgroups_mae.csv").set_index("level")
    w = d.loc[["adverse weather at origin or destination", "no adverse weather"]]  # a partition of all flights
    overall = float((w.flights * (w.mae_schedule - w.mae_ml)).sum() / w.flights.sum())
    rows = [("model estimates a delay", "Model expects a delay"),
            ("adverse weather at origin or destination", "Bad weather at either airport"),
            ("7+ hubs with adverse weather (3 h)", "Bad weather at 7+ of 30 hubs"),
            ("evening", "Evening departures"),
            (None, "All flights"),
            ("no adverse weather", "Calm weather"),
            ("morning", "Morning departures")]
    fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=250)
    for i, (level, label) in enumerate(rows):
        y = len(rows) - 1 - i
        if level is None:
            v, lo, hi, color, text = overall, None, None, ZERO, label
        else:
            r = d.loc[level]
            v, lo, hi, color = -r.diff_vs_schedule, -r.diff_vs_schedule_ci_high, -r.diff_vs_schedule_ci_low, BLUE
            text = f"{label}  ({r.share:.0%} of flights)"
        ax.barh(y, v, 0.62, color=color, zorder=2)
        if lo is not None:
            ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, elinewidth=1.1, capsize=3, zorder=3)
        ax.text((hi if hi is not None else v) + 0.08, y, f"{v:.1f}", va="center", fontsize=13, color=INK,
                fontweight="bold" if level is None else "normal")
        ax.text(-0.08, y, text, va="center", ha="right", fontsize=13, color=INK,
                fontweight="bold" if level is None else "normal")
    ax.set_yticks([])
    ax.set_xlim(0, 4.9)
    ax.set_xlabel("Minutes closer than guessing “on time”")
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.spines["left"].set_visible(False)
    fig.tight_layout(pad=0.4)
    save(fig, "travel_day_subgroups.png")
    return overall


def averages(kind):
    """Average per test year for our model and two baselines (lower is better).
    booking: avoidable minutes per trip (frames_booking.csv); travel: error per flight (travel_minutes/frames_mae.csv)."""
    years = ["2023", "2024", "2025", "2026H1"]
    if kind == "booking":
        f = pd.read_csv(ROOT / "results/ml_v2/frames_booking.csv", dtype={"frame": str})
        col, roles = "minutes_regret_value", [("ML (selected)", "Our model", BLUE),
                                              ("best baseline (selected)", "Logistic regression (best baseline)", BLUE_LIGHT),
                                              ("current practice", "Highest on-time rate", GRAY)]
        ylabel, name = "Minutes per trip", "booking_averages.png"
    else:
        f = pd.read_csv(ROOT / "results/ml_v2/travel_minutes/frames_mae.csv", dtype={"frame": str})
        col, roles = "mae", [("ML (selected)", "Our model", BLUE),
                             ("best baseline (selected)", "Linear model (best baseline)", BLUE_LIGHT),
                             ("current practice", "Assume “on time”", GRAY)]
        ylabel, name = "Minutes per flight", "travel_averages.png"
    f = f[f.reference == "best baseline (selected)"].drop_duplicates(["frame", "role"]).set_index(["role", "frame"])
    fig, ax = plt.subplots(figsize=(7.3, 4.4), dpi=250)
    x, w = np.arange(len(years)), 0.27
    top = 0
    for i, (role, label, color) in enumerate(roles):
        v = np.array([f.loc[(role, y), col] for y in years], dtype=float)
        top = max(top, v.max())
        xs = x + (i - 1) * (w + 0.02)
        ax.bar(xs, v, w, color=color, label=label, zorder=2)
        for xi, vi in zip(xs, v):
            ax.text(xi, vi + 0.25, f"{vi:.1f}", ha="center", va="bottom", fontsize=11, color=INK,
                    fontweight="bold" if i == 0 else "normal")
    ax.set_xticks(x, ["2023", "2024", "2025", "2026 H1"], fontsize=13, color=INK)
    ax.set_ylabel(ylabel + " (lower is better)")
    ax.set_ylim(0, top * 1.32)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.legend(loc="upper left", fontsize=12, ncol=1, handlelength=1.2, borderaxespad=0.2)
    fig.tight_layout(pad=0.4)
    save(fig, name)


def temporal():
    d = pd.read_csv(ROOT / "results/ml_v2/temporal/frozen_vs_retrained.csv")
    test = sorted(d.quarter.unique())
    fig, ax = plt.subplots(figsize=(7.4, 4.3), dpi=250)
    x = np.arange(len(test))
    ax.axhline(0, color=ZERO, lw=1.2, zorder=1)
    ax.text(-0.25, -0.17, "no better than picking by on-time rate", color=MUTED, fontsize=11, ha="left", va="top")
    for method, label, color in [("retrained", "Retrained every quarter", BLUE),
                                 ("frozen 2023Q1", "Frozen at 2023 Q1", ORANGE)]:
        s = d[d.method == method].set_index("quarter").loc[test]
        ax.fill_between(x, -s.diff_vs_on_time_ci_high, -s.diff_vs_on_time_ci_low, color=color, alpha=0.16, lw=0, zorder=2)
        ax.plot(x, -s.diff_vs_on_time, color=color, lw=2.4, marker="o", ms=5, zorder=3, label=label)
    ax.set_xticks(x, [f"Q1\n{q[:4]}" if q.endswith("Q1") else q[4:] for q in test], fontsize=12)
    ax.set_ylabel("Minutes saved per trip\nvs. picking by on-time rate")
    ax.set_ylim(-1.3, 2.4)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.legend(loc="lower left", fontsize=12, handlelength=1.6, borderaxespad=0.2)
    fig.tight_layout(pad=0.4)
    save(fig, "temporal_frozen_vs_retrained.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for k, (v, lo, hi) in booking_gains().items():
        print(k, np.round(v, 2), np.round(lo, 2), np.round(hi, 2))
    print("travel day, all flights:", round(travel_day(), 2))
    averages("booking")
    averages("travel")
    temporal()
