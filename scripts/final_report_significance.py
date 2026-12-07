"""Significance tests and error bars for the final report (no hand-copied numbers).

    python scripts/final_report_significance.py

Inputs are the result files already in the repository (no unit-level parquet files are needed):
  results/ml_v2/frames_booking.csv, results/ml_v2/travel_minutes/frames_mae.csv   (Table 1)
  results/ml_v2/travel_minutes/subgroups_mae.csv                                  (Table 2)
  results/ml_v2/report/heads_booking.csv                                          (classifier vs. Tweedie)
  results/ml_v2/temporal/summary.json, results/ml_v2/temporal/sweep/summary.json  (Module 2)
  results/ml_v2/matrix_booking.csv, results/ml_v2/travel_minutes/matrix.csv       (every method, by quarter)

Two tests:
1. Day-bootstrap p-values. Every comparison in the report already has a paired 95% percentile interval from
   2,000 resamples of whole days. Its two-sided p-value is recovered from the interval with the normal
   approximation (Altman and Bland, BMJ 2011;343:d2090): SE = (high - low) / (2 * 1.96), z = estimate / SE.
   p-values are Holm-adjusted within each table (or, for comparisons quoted only in the text, within the group
   of comparisons the sentence makes). A star marks Holm-adjusted p < 0.05.
2. Quarter-level test, every method against ours. For each of the 14 test quarters 2023Q1-2026Q2, the method's
   score minus ours (each quarter's model is a separate fit, so this varies with training as well as with the
   days). Mean over quarters, an exact two-sided sign-flip permutation p-value over all 2^14 sign patterns
   (Holm-adjusted over the methods of each task), and a 95% interval from inverting that test.

Outputs: results/ml_v2/report/significance_main.csv, quarter_tests_{booking,travel_day}.csv;
docs/final_report/tables/{main_results,subgroups,significance_main}.tex; docs/final_report/figures/gains_by_year.pdf;
then the appendix tables through final_report_tables.write_latex().
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import final_report_tables as T  # noqa: E402

OUT = ROOT / "results/ml_v2/report"
TABLES = ROOT / "docs/final_report/tables"
FIGURES = ROOT / "docs/final_report/figures"
YEARS = ["2022", "2023", "2024", "2025", "2026H1"]
YEAR_TEX = {"2022": "2022$^\\dagger$", "2023": "2023", "2024": "2024", "2025": "2025", "2026H1": "2026\\,H1",
            "2026": "2026\\,H1"}
TEST_QUARTERS = [f"{y}Q{q}" for y in range(2023, 2026) for q in range(1, 5)] + ["2026Q1", "2026Q2"]
Z = stats.norm.ppf(0.975)
ALPHA = 0.05


# ---------------------------------------------------------------- statistics
def p_from_ci(est, low, high):
    """Two-sided p-value of H0: difference = 0, from a 95% interval (normal approximation)."""
    se = (high - low) / (2 * Z)
    if se <= 0:
        return np.nan
    return float(2 * stats.norm.sf(abs(est) / se))


def holm(p):
    """Holm step-down adjusted p-values (NaN entries are left out of the family)."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    m, running = len(order), 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        out[i] = min(1.0, running)
    return out


_SIGNS = {}


def _signs(n):
    if n not in _SIGNS:
        _SIGNS[n] = np.array(list(itertools.product([1.0, -1.0], repeat=n)))
    return _SIGNS[n]


def sign_flip_p(d, shifts=0.0):
    """Exact two-sided sign-flip permutation p-value for mean(d) = shift (vectorized over an array of shifts)."""
    d = np.asarray(d, dtype=float)
    S = _signs(len(d))
    x = np.atleast_1d(np.asarray(shifts, dtype=float))
    null = np.abs((S @ d)[:, None] - np.outer(S.sum(axis=1), x))  # |sum of signed (d - x)|
    observed = np.abs(d.sum() - len(d) * x)
    p = (null >= observed[None, :] - 1e-9).mean(axis=0)
    return float(p[0]) if np.ndim(shifts) == 0 else p


def sign_flip_ci(d, level=0.95, grid=4001):
    """Interval for the mean by inverting the sign-flip test: every shift it does not reject at 1 - level.
    It excludes 0 exactly when the test's p-value is below 1 - level (resolution: range of d / 4000)."""
    d = np.asarray(d, dtype=float)
    span = d.max() - d.min()
    shifts = np.linspace(d.min() - 0.05 * span, d.max() + 0.05 * span, grid)
    kept = shifts[sign_flip_p(d, shifts) >= 1 - level]
    return float(kept.min()), float(kept.max())


def fmt_p(p):
    if np.isnan(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def star(p_adj):
    return (not np.isnan(p_adj)) and p_adj < ALPHA


def cell(est, low, high, p_adj):
    """\\eci{est}{low}{high}, or \\ecis (estimate with a star) when the Holm-adjusted p-value is below 0.05."""
    macro = "\\ecis" if star(p_adj) else "\\eci"
    return f"{macro}{{{T.num(est)}}}{{{T.num(low)}}}{{{T.num(high)}}}"


def family(rows, name):
    """rows: dicts with est/low/high -> DataFrame with p and Holm-adjusted p within this family."""
    df = pd.DataFrame(rows)
    df["p"] = [p_from_ci(r.est, r.low, r.high) for r in df.itertuples()]
    df["p_holm"] = holm(df.p)
    df["family"] = name
    return df


# ---------------------------------------------------------------- Table 1: test results by year
def main_results():
    b = pd.read_csv(ROOT / "results/ml_v2/frames_booking.csv", dtype={"frame": str})
    t = pd.read_csv(ROOT / "results/ml_v2/travel_minutes/frames_mae.csv", dtype={"frame": str})
    rows = []
    for task, f, value, lo, hi in [("booking", b, "minutes_regret_value", "minutes_regret_diff_ci_low",
                                    "minutes_regret_diff_ci_high"),
                                   ("travel_day", t, "mae", "mae_diff_ci_low", "mae_diff_ci_high")]:
        for year in YEARS:
            ours = f[(f.frame == year) & (f.role == "ML (selected)")]
            for ref, label in [("current practice", "current practice"),
                               ("best baseline (selected)", "best baseline")]:
                other = f[(f.frame == year) & (f.role == ref)].iloc[0][value]
                mine = ours[ours.reference == ref].iloc[0]
                # gain = reference minus ours; the stored interval is for ours minus reference
                rows.append(dict(task=task, year=year, comparison=f"gain over {label}", ours=mine[value],
                                 reference=other, est=other - mine[value], low=-mine[hi], high=-mine[lo]))
    return family(rows, "Table 1")


def main_results_tex(df):
    lines = []
    heads = {"booking": "\\multicolumn{6}{@{}l}{\\rlap{\\textit{Booking: regret per trip. Current practice: book the "
                        "highest on-time rate.\n      Best baseline: logistic regression.}}} \\\\",
             "travel_day": "\\multicolumn{6}{@{}l}{\\rlap{\\textit{Travel day: error of the delay estimate per flight. "
                           "Current practice: assume\n      on time. Best baseline: linear median regression.}}} \\\\"}
    for task in ["booking", "travel_day"]:
        if task == "travel_day":
            lines.append("\\midrule")
        lines.append(heads[task])
        for year in YEARS:
            g = df[(df.task == task) & (df.year == year)].set_index("comparison")
            cp, bb = g.loc["gain over current practice"], g.loc["gain over best baseline"]
            lines.append(f"{YEAR_TEX[year]} & {cp.ours:.2f} & {cp.reference:.2f} & {bb.reference:.2f} & "
                         f"{cell(cp.est, cp.low, cp.high, cp.p_holm)} & {cell(bb.est, bb.low, bb.high, bb.p_holm)} \\\\")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- Table 2: travel-day subgroups
SUBGROUPS = [  # (group, level, label, rule after the row)
    ("estimate", "model estimates a delay", "Model expects a delay", False),
    ("estimate", "model estimates on time", "Model expects on time", True),
    ("weather", "adverse weather at origin or destination", "Bad weather at either airport", False),
    ("weather", "no adverse weather", "No bad weather", True),
    ("network", "7+ hubs with adverse weather (3 h)", "Bad weather at 7+ hubs", False),
    ("network", "0-2 hubs", "Bad weather at 0--2 hubs", True),
    ("departure", "evening", "Evening (17:00 or later)", False),
    ("departure", "morning", "Morning (before 12:00)", True),
    ("endpoints", "hub to hub", "Hub to hub", False),
    ("endpoints", "hub to non-hub airport", "Hub and non-hub airport", False),
]


def subgroups():
    """Every subgroup comparison that was run (17 subgroups x 2 references); Table 2 shows 10 of the subgroups.
    'Model estimates on time' against the schedule is not tested: there the estimate is within half a minute of
    the schedule by definition, so the difference is zero by construction."""
    s = pd.read_csv(ROOT / "results/ml_v2/travel_minutes/subgroups_mae.csv")
    rows = []
    for r in s.itertuples():
        for ref, col, other in [("assume on time", "diff_vs_schedule", r.mae_schedule),
                                ("best baseline", "diff_vs_baseline", r.mae_best_baseline)]:
            est, lo, hi = -getattr(r, col), -getattr(r, col + "_ci_high"), -getattr(r, col + "_ci_low")
            definitional = r.level == "model estimates on time" and ref == "assume on time"
            rows.append(dict(task="travel_day", year="2023-2026H1", comparison=f"{r.group}: {r.level}, gain over {ref}",
                             group=r.group, level=r.level, ref=ref, share=r.share, ours=r.mae_ml, reference=other,
                             est=est, low=lo, high=hi, definitional=definitional))
    df = family(rows, "Table 2")
    df.loc[df.definitional, ["p", "p_holm"]] = np.nan
    df["p_holm"] = holm(df.p)
    return df


def subgroups_tex(df):
    lines = []
    for group, level, label, rule in SUBGROUPS:
        g = df[(df.group == group) & (df.level == level)].set_index("ref")
        s, b = g.loc["assume on time"], g.loc["best baseline"]
        lines.append(f"{label} & {100 * s.share:.0f} & {s.ours:.1f} & {s.reference:.1f} & "
                     f"{cell(s.est, s.low, s.high, s.p_holm)} & {cell(b.est, b.low, b.high, b.p_holm)} \\\\")
        if rule:
            lines.append("\\rowsep")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- comparisons quoted in the text
def heads():
    """Classifier minus Tweedie regression (same selection rule within each family), test years 2023-2026H1."""
    h = pd.read_csv(ROOT / "results/ml_v2/report/heads_booking.csv", dtype={"frame": str})
    h = h[h.frame != "2022"]
    return family([dict(task="booking", year=r.frame, comparison="classifier over Tweedie regression",
                        est=r.diff, low=r.diff_ci_low, high=r.diff_ci_high) for r in h.itertuples()],
                  "Classifier vs. Tweedie (Sec. 4.3)")


def module2():
    """The by-year table (tab:frozen), the anchor sweep (tab:sweep), the configurations (tab:configs) and the
    re-choosing comparisons quoted in Section 5."""
    summary = json.loads((ROOT / "results/ml_v2/temporal/summary.json").read_text())
    sweep = {(r["anchor"], r["model"]): r for r in T.sweep()}
    years = ["2023", "2024", "2025", "2026"]
    rows = []
    for y in years:
        e, lo, hi = summary["saved_vs_on_time_by_year"]["retrained"][y]
        rows.append(dict(table="frozen", anchor="system", model="system", kind="saved", year=y, est=e, low=lo, high=hi))
    for anchor, model in [("2023Q1", "lightgbm tweedie default params"), ("2023Q1", "lightgbm trial 08"),
                          ("2024Q1", "lightgbm trial 08")]:
        r = sweep[(anchor, model)]
        for kind, key in [("frozen saved", "frozen_saved"), ("retrained saved", "refit_saved"), ("loss", "cost")]:
            for y in years:
                if f"{key}_{y}" in r:
                    e, lo, hi = r[f"{key}_{y}"]
                    rows.append(dict(table="frozen", anchor=anchor, model=model, kind=kind, year=y, est=e, low=lo,
                                     high=hi))
    frozen = family(rows, "Table: frozen by year")
    rows = []
    for r in sorted([r for r in T.sweep() if r["model"] == "lightgbm trial 08"], key=lambda r: r["anchor"]):
        for kind, key in [("frozen saved", "frozen_saved_from2024"), ("loss", "cost_from2024")]:
            e, lo, hi = r[key]
            rows.append(dict(table="sweep", anchor=r["anchor"], model=r["model"], kind=kind, year="2024-2026H1",
                             est=e, low=lo, high=hi,
                             data_to=pd.Timestamp(r["early_stopping"].split("..")[1]).strftime("%b %Y")))
    e, lo, hi = sorted([r for r in T.sweep() if r["model"] == "lightgbm trial 08"],
                       key=lambda r: r["anchor"])[0]["refit_saved_from2024"]
    rows.append(dict(table="sweep", anchor="retrained", model="lightgbm trial 08", kind="retrained saved",
                     year="2024-2026H1", est=e, low=lo, high=hi))
    sweep_f = family(rows, "Table: anchor sweep")
    rows = [dict(table="configs", anchor="2024Q1", model=r["model"], kind="loss", year="2024-2026H1",
                 est=r["cost_from2024"][0], low=r["cost_from2024"][1], high=r["cost_from2024"][2])
            for r in T.sweep() if r["anchor"] == "2024Q1"]
    configs = family(rows, "Table: configurations")
    re = summary["refit_same_config_minus_retrained_by_year"]["refit 2023Q1"]["2023"]
    pooled = summary["pooled_from_2024Q1"]["refit 2023Q1"]["diff_vs_retrained"]
    # both stored as (retrained 2023Q1 model) minus (our system), in regret; shown as the advantage of the better one
    rechoose = family([dict(table="text", anchor="2023Q1", model="retrained 2023Q1 model better than system by",
                            kind="re-choosing", year="2023", est=-re[0], low=-re[2], high=-re[1]),
                       dict(table="text", anchor="2023Q1", model="system better than retrained 2023Q1 model by",
                            kind="re-choosing", year="2024-2026H1", est=pooled[0], low=pooled[1], high=pooled[2])],
                      "Re-choosing (Sec. 5.4)")
    return pd.concat([frozen, sweep_f, configs, rechoose], ignore_index=True)


# ---------------------------------------------------------------- every method against ours, by quarter
def quarterly(name):
    if name == "booking":
        m = pd.read_csv(ROOT / "results/ml_v2/matrix_booking.csv")
        f = pd.read_csv(ROOT / "results/ml_v2/frames_booking.csv", dtype={"frame": str})
        score = "minutes_regret"
    else:
        m = pd.read_csv(ROOT / "results/ml_v2/travel_minutes/matrix.csv")
        f = pd.read_csv(ROOT / "results/ml_v2/travel_minutes/frames_mae.csv", dtype={"frame": str})
        score = "mae_minutes"
    wide = m.pivot(index="method", columns="period", values=score)
    picks = {}
    for s in f[f.role == "ML (selected)"].picks.unique():
        picks.update(dict(p.split("=", 1) for p in s.split(";")))
    wide.loc["selected (per quarter)"] = [wide.at[picks[q], q] if q in picks else np.nan for q in wide.columns]
    return wide


def quarter_tests(name):
    wide = quarterly(name)[TEST_QUARTERS]
    ours = wide.loc["selected (per quarter)"]
    rows = []
    for method, r in wide.drop("selected (per quarter)").iterrows():
        d = (r - ours).to_numpy()  # positive: ours is better (lower regret or error)
        low, high = sign_flip_ci(d)
        rows.append(dict(method=method, quarters=len(d), mean_diff=d.mean(), low=low, high=high, ours_better=int((d > 0).sum()), ties=int((np.abs(d) < 5e-4).sum()),
                         p=sign_flip_p(d)))
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p)
    return df


# ---------------------------------------------------------------- appendix table of every quoted comparison
def significance_tex(main, hd, m2):
    def block(title, df, label):
        out = [f"\\addlinespace\n\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\"]
        for r in df.itertuples():
            year = YEAR_TEX.get(r.year, r.year.replace("-", "--").replace("2026H1", "2026\\,H1"))
            out.append(f"\\quad {label(r)} & {year} & {cell(r.est, r.low, r.high, r.p_holm)} & {fmt_p(r.p)} & "
                       f"{fmt_p(r.p_holm)} \\\\")
        return out

    lines = []
    for task, title in [("booking", "Booking, \\cref{tab:results}: regret saved per trip"),
                        ("travel_day", "Travel day, \\cref{tab:results}: minutes closer per flight")]:
        for comp, label in [("gain over current practice", "Over current practice"),
                            ("gain over best baseline", "Over best baseline")]:
            lines += block(f"{title}, {label.lower()}", main[(main.task == task) & (main.comparison == comp)],
                           lambda r: "")
    lines += block("Booking: classifier over Tweedie regression, regret per trip (\\cref{sec:built})", hd, lambda r: "")
    f = m2[(m2.table == "frozen") & (m2.model == "lightgbm tweedie default params")]
    lines += block("Module 2: model chosen for 2023\\,Q1, frozen (\\cref{tab:frozen})", f,
                   lambda r: {"frozen saved": "Saved", "retrained saved": "Retrained, saved",
                              "loss": "Loss from freezing"}[r.kind])
    # our system's saving is the booking gain over current practice above, so it is not repeated
    f = m2[(m2.table == "sweep") & (m2.kind == "loss")]
    lines += block("Module 2: trial 08 frozen, loss from freezing (\\cref{tab:sweep})", f,
                   lambda r: f"Data to {r.data_to}")
    lines += block("Module 2: re-choosing the model (\\cref{sec:shift})", m2[m2.table == "text"],
                   lambda r: "Retrained 2023\\,Q1 model over our system" if r.year == "2023"
                   else "Our system over retrained 2023\\,Q1 model")
    lines[0] = lines[0].replace("\\addlinespace\n", "")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- figure: gains by year with 95% error bars
def figure(main):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    muted, grid, zero = "#5b6472", "#e3e6ea", "#9aa1ab"
    plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8,
                         "axes.edgecolor": zero, "axes.labelcolor": muted, "xtick.color": muted,
                         "ytick.color": muted, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6, "xtick.major.size": 0, "ytick.major.size": 0})
    series = [("gain over current practice", "Over current practice", "#2a78d6", -0.13),
              ("gain over best baseline", "Over best baseline", "#eb6834", 0.13)]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.55), sharey=False)
    x = np.arange(len(YEARS))
    for ax, task, title in [(axes[0], "booking", "Booking"), (axes[1], "travel_day", "Travel day")]:
        ax.axhline(0, color=zero, lw=0.9, zorder=1)
        for comp, label, color, dx in series:
            d = main[(main.task == task) & (main.comparison == comp)].set_index("year").loc[YEARS]
            for i, (year, r) in enumerate(d.iterrows()):
                supp = year == "2022"
                ax.errorbar(i + dx, r.est, yerr=[[r.est - r.low], [r.high - r.est]], fmt="o", ms=3.6,
                            color=color, mfc="white" if supp else color, mew=1.1, elinewidth=1.2, capsize=0,
                            zorder=3)
        ax.set_xticks(x, ["2022", "2023", "2024", "2025", "26 H1"], fontsize=6.5)
        ax.set_title(title, fontsize=7.2, color="#191919", loc="left", pad=3)
        ax.yaxis.grid(True, color=grid, lw=0.6, zorder=0)
        ax.set_xlim(-0.5, len(YEARS) - 0.5)
        ax.set_ylim(bottom=min(-0.3, ax.get_ylim()[0]))
        ax.tick_params(axis="y", labelsize=6.5)
    axes[0].set_ylabel("Gain, minutes", fontsize=7)
    handles = [Line2D([], [], color=c, marker="o", ms=3.6, lw=1.2, label=l) for _, l, c, _ in series]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=2, fontsize=6.8, handlelength=1.5,
               bbox_to_anchor=(0.5, -0.02), columnspacing=1.2)
    fig.tight_layout(pad=0.3, rect=(0, 0.1, 1, 1), w_pad=1.2)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "gains_by_year.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / "gains_by_year.png", dpi=250, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main, sub, hd, m2 = main_results(), subgroups(), heads(), module2()
    allc = pd.concat([main, sub, hd, m2], ignore_index=True)
    allc.to_csv(OUT / "significance_main.csv", index=False, float_format="%.6g")
    for name in ["booking", "travel_day"]:
        q = quarter_tests(name)
        q.to_csv(OUT / f"quarter_tests_{name}.csv", index=False, float_format="%.6g")
        print(f"\n{name}: every method minus ours, 14 quarters 2023Q1-2026Q2")
        print(q.round(4).to_string(index=False))
    (TABLES / "main_results.tex").write_text(main_results_tex(main))
    (TABLES / "subgroups.tex").write_text(subgroups_tex(sub))
    (TABLES / "significance_main.tex").write_text(significance_tex(main, hd, m2))
    figure(main)
    T.write_latex()
    cols = ["family", "task", "year", "comparison", "est", "low", "high", "p", "p_holm"]
    print("\nNot significant after Holm (p_holm >= 0.05):")
    ns = allc[~(allc.p_holm < ALPHA)]
    print(ns.reindex(columns=cols + ["table", "anchor", "model", "kind"]).round(4).to_string(index=False))
