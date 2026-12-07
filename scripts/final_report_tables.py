"""Every method's test score by year, for the final report's appendix (no hand-copied numbers).

    python scripts/final_report_tables.py          # -> results/ml_v2/report/all_methods_{booking,travel_day}.csv
    python scripts/final_report_tables.py --latex  # only rewrite docs/final_report/tables/ from the CSVs (no unit files)

Significance stars and the "every method against ours" columns come from scripts/final_report_significance.py, which
calls write_latex() itself after writing its CSVs.

Booking: mean regret (minutes per trip) over all choice sets of the year's quarters
(results/ml_v2/matrix/booking/<quarter>_units.parquet). Travel day: MAE of the delay estimate (minutes per
flight) over all flights (results/ml_v2/travel_minutes/matrix/<quarter>_units.parquet, per-day sums).
Every method is retrained for every quarter exactly as in deployment; "selected" is the per-quarter choice
of the selection rule (results/ml_v2/frames_*.csv), the other rows are fixed configurations.
"""
import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/ml_v2/report"
YEARS = {"2022": ["2022Q1", "2022Q2", "2022Q3", "2022Q4"], "2023": ["2023Q1", "2023Q2", "2023Q3", "2023Q4"],
         "2024": ["2024Q1", "2024Q2", "2024Q3", "2024Q4"], "2025": ["2025Q1", "2025Q2", "2025Q3", "2025Q4"],
         "2026H1": ["2026Q1", "2026Q2"]}


def booking():
    rows = []
    for year, qs in YEARS.items():
        u = pd.concat([pd.read_parquet(ROOT / f"results/ml_v2/matrix/booking/{q}_units.parquet",
                                       columns=["method", "minutes_regret"]) for q in qs])
        g = u.groupby(u.method.astype(str)).minutes_regret.agg(["mean", "size"])
        rows += [{"method": m, "year": year, "value": r["mean"], "units": r["size"]} for m, r in g.iterrows()]
    return pd.DataFrame(rows)


def travel_day():
    rows = []
    for year, qs in YEARS.items():
        u = pd.concat([pd.read_parquet(ROOT / f"results/ml_v2/travel_minutes/matrix/{q}_units.parquet",
                                       columns=["method", "abs_sum", "n"]) for q in qs])
        g = u.groupby(u.method.astype(str))[["abs_sum", "n"]].sum()
        rows += [{"method": m, "year": year, "value": r.abs_sum / r.n, "units": int(r.n)} for m, r in g.iterrows()]
    return pd.DataFrame(rows)


def selected(path, column):
    f = pd.read_csv(ROOT / path, dtype={"frame": str})
    f = f[(f.role == "ML (selected)")].drop_duplicates("frame")
    return pd.DataFrame({"method": "selected (per quarter)", "year": f.frame, "value": f[column],
                         "units": f.units if "units" in f else None})


def all_methods():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df, sel in [("booking", booking(), selected("results/ml_v2/frames_booking.csv", "minutes_regret_value")),
                          ("travel_day", travel_day(), selected("results/ml_v2/travel_minutes/frames_mae.csv", "mae"))]:
        df = pd.concat([sel, df], ignore_index=True)
        wide = df.pivot(index="method", columns="year", values="value")[list(YEARS)]
        wide = wide.sort_values("2025")
        wide.to_csv(OUT / f"all_methods_{name}.csv", float_format="%.6f")
        print(name)
        print(wide.round(2).to_string())


# ---- LaTeX tables for the final report's appendix (docs/final_report/tables/) ----
# Style: an estimate and its 95% interval share one right-aligned cell, \eci{est}{low}{high} (main.tex: the interval
# is gray, in a box of fixed width \ciw, so estimates line up); \ens{est} is an estimate without one.
NAMES = {
    "selected (per quarter)": "Ours (model chosen each quarter)",
    "lightgbm trial 08": "LightGBM trial 08 (our final model)",
    "lightgbm trial 03": "LightGBM trial 03 (previous final model)",
    "lightgbm trial 07": "LightGBM trial 07",
    "lightgbm trial 16": "LightGBM trial 16",
    "lightgbm default params": "LightGBM, default settings",
    "lightgbm tweedie trial 06": "LightGBM Tweedie, trial 06",
    "lightgbm tweedie default params": "LightGBM Tweedie, default settings",
    "logistic C=10.0": "Logistic regression, all inputs ($C=10$)",
    "random forest leaf=500 max_features=0.1": "Random forest (500 rows per leaf, 10\\% of inputs per split)",
    "mlp (128, 64) alpha=0.0001": "MLP (128, 64)",
    "A1 published on-time %": "Highest on-time rate (current practice)",
    "A2 major-disruption frequency": "Lowest disruption frequency",
    "A3 earliest departure": "Earliest departure",
    "A5 historical average delay": "Lowest historical average delay",
    "C logistic regression (baseline)": "Logistic regression (best baseline)",
    "Cm logistic regression, expected minutes (baseline)": "Logistic regression, expected minutes",
    "lightgbm distribution trial 09": "Distribution model, trial 09 (our final model)",
    "lightgbm distribution trial 01": "Distribution model, trial 01",
    "lightgbm distribution 00": "Distribution model, hand-set 00",
    "lightgbm distribution 01": "Distribution model, hand-set 01",
    "lightgbm L1 trial 00": "LightGBM absolute loss, trial 00",
    "lightgbm L1 trial 02": "LightGBM absolute loss, trial 02",
    "lightgbm L1 reference": "LightGBM absolute loss, reference",
    "lightgbm Huber reference": "LightGBM Huber loss, reference",
    "lightgbm L2 reference": "LightGBM squared error, reference",
    "lightgbm tweedie trial 03": "LightGBM Tweedie, trial 03",
    "lightgbm tweedie trial 04": "LightGBM Tweedie, trial 04",
    "linear regression, all features": "Ridge regression, all inputs",
    "linear median regression, all features": "Linear median regression, all inputs",
    "S schedule (assume on time)": "Assume on time (current practice)",
    "K constant (training mean)": "Constant (training mean)",
    "C1 linear median regression (baseline)": "Linear median regression (best baseline)",
    "Cm logistic regression, expected minutes": "Logistic regression, expected minutes",
}
BASELINES = {"A1 published on-time %", "A2 major-disruption frequency", "A3 earliest departure",
             "A5 historical average delay", "C logistic regression (baseline)",
             "Cm logistic regression, expected minutes (baseline)", "S schedule (assume on time)",
             "K constant (training mean)", "C1 linear median regression (baseline)",
             "Cm logistic regression, expected minutes"}


def num(x):
    return f"$-${abs(x):.2f}" if round(x, 2) < 0 else f"{x:.2f}"


def est_ci(values, stars=None):
    """(estimate, low, high) or None for each row -> '\\eci{estimate}{low}{high}' cells ('' for None).
    stars: one bool per row; True gives '\\ecis' (the estimate with a star: Holm-adjusted p < 0.05)."""
    stars = stars or [False] * len(values)
    return ["" if v is None else f"\\{'ecis' if s else 'eci'}{{{num(v[0])}}}{{{num(v[1])}}}{{{num(v[2])}}}"
            for v, s in zip(values, stars)]


SIGNIFICANCE = OUT / "significance_main.csv"


def starred(table, anchor, model, kind, year):
    """Holm-adjusted p < 0.05 for one Module 2 comparison (False if the significance script has not run)."""
    if not SIGNIFICANCE.exists():
        return False
    s = pd.read_csv(SIGNIFICANCE, dtype=str)
    hit = s[(s.table == table) & (s.anchor == anchor) & (s.model == model) & (s.kind == kind) & (s.year == year)]
    assert len(hit) <= 1, hit
    return len(hit) == 1 and float(hit.p_holm.iloc[0]) < 0.05


def quarter_cells(name, method):
    """'Ours better by' over the 14 test quarters, with a t interval, and the number of quarters ours was better."""
    path = OUT / f"quarter_tests_{name}.csv"
    if method == "selected (per quarter)" or not path.exists():
        return ["", ""]
    q = pd.read_csv(path).set_index("method").loc[method]
    return est_ci([(q.mean_diff, q.low, q.high)], [q.p_holm < 0.05]) + [f"{int(q.ours_better)}/{int(q.quarters)}"]


def latex_rows(name):
    wide = pd.read_csv(OUT / f"all_methods_{name}.csv", index_col="method")
    ours = wide.loc[["selected (per quarter)"]]
    rest = wide.drop("selected (per quarter)")
    base = rest[[m in BASELINES for m in rest.index]]
    cand = rest.drop(base.index)
    best = wide.min()
    lines = []
    for label, block in [(None, ours), ("Candidate configurations", cand),
                         ("Baselines", base)]:
        if label:
            lines.append(f"\\midrule\n\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{label}}}}} \\\\")
        for m, r in block.iterrows():
            cells = [f"\\textbf{{{v:.2f}}}" if f"{v:.2f}" == f"{best[y]:.2f}" else f"{v:.2f}" for y, v in r.items()]
            lines.append(NAMES[m] + " & " + " & ".join(cells + quarter_cells(name, m)) + " \\\\")
    return "\n".join(lines) + "\n"


def module2_rows():
    d = pd.read_csv(ROOT / "results/ml_v2/temporal/frozen_vs_retrained.csv")
    w = d.pivot(index="quarter", columns="method", values="regret")
    cols = ["retrained", "on-time rate", "frozen 2023Q1", "refit 2023Q1", "frozen 2024Q1", "frozen 2022Q1",
            "refit 2022Q1"]
    lines = []
    for q, r in w[cols].iterrows():
        cells = ["" if pd.isna(r[c]) else f"{r[c]:.2f}" for c in cols]
        lines.append(f"{q[:4]}\\,{q[4:]} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"


# ---- Module 2 anchor sweep (results/ml_v2/temporal/sweep/summary.json, scripts/temporal_sweep.py) ----
SWEEP = ROOT / "results/ml_v2/temporal/sweep/summary.json"


def sweep():
    return json.loads(SWEEP.read_text())


def sweep_rows(model):
    """Our model trained once at each date (labelled by the end of its data), scored 2024Q1-2026Q2."""
    rows = sorted([r for r in sweep() if r["model"] == model], key=lambda r: r["anchor"])
    loss = est_ci([r["cost_from2024"] for r in rows],
                  [starred("sweep", r["anchor"], model, "loss", "2024-2026H1") for r in rows])
    saved = est_ci([r["frozen_saved_from2024"] for r in rows] + [rows[0]["refit_saved_from2024"]],
                   [starred("sweep", r["anchor"], model, "frozen saved", "2024-2026H1") for r in rows]
                   + [starred("sweep", "retrained", model, "retrained saved", "2024-2026H1")])
    lines = []
    for r, cell, s in zip(rows, loss, saved):
        covid = "$^\\ddagger$" if r["early_stopping_in_covid"] > 0.5 else ""
        end = pd.Timestamp(r["early_stopping"].split("..")[1]).strftime("%b %Y")
        lines.append(f"{end}{covid} & {100 * r['covid_share_of_fit']:.0f} & {r['trees']} & {s} & {cell} \\\\")
    lines.append(f"\\midrule\nRetrained every quarter & & & {saved[-1]} & \\\\")
    return "\n".join(lines) + "\n"


def config_rows():
    """Every shortlisted LightGBM booking configuration frozen at 2024Q1."""
    specs = json.loads((ROOT / "results/ml_v2/candidates_booking.json").read_text())["candidates"]
    rows = sorted([r for r in sweep() if r["anchor"] == "2024Q1"], key=lambda r: r["cost_from2024"][0])
    pooled = est_ci([r["cost_from2024"] for r in rows],
                    [starred("configs", "2024Q1", r["model"], "loss", "2024-2026H1") for r in rows])
    lines = []
    for r, cell in zip(rows, pooled):
        lines.append(f"{NAMES[r['model']]} & {specs[r['model']]['train_years']:.0f} & "
                     f"{100 * r['covid_share_of_fit']:.0f} & {r['trees']} & "
                     + " & ".join(num(r[f"cost_{y}"][0]) for y in ["2024", "2025", "2026"])
                     + f" & {cell} \\\\")
    return "\n".join(lines) + "\n"


def by_year_rows():
    """Saved against the on-time pick by test year: the system, and three models frozen vs. retrained."""
    retrained = json.loads((ROOT / "results/ml_v2/temporal/summary.json").read_text())["saved_vs_on_time_by_year"]["retrained"]
    pick = {(r["anchor"], r["model"]): r for r in sweep()}
    years = ["2023", "2024", "2025", "2026"]
    models = [("2023Q1", "lightgbm tweedie default params",
               "Model chosen for 2023\\,Q1 (LightGBM Tweedie, default settings), trained for 2023\\,Q1"),
              ("2023Q1", "lightgbm trial 08", "LightGBM trial 08 (our final model), trained for 2023\\,Q1"),
              ("2024Q1", "lightgbm trial 08", "LightGBM trial 08 (our final model), trained for 2024\\,Q1")]
    def row(values, keys):
        return " & ".join(est_ci([v], [starred("frozen", *k)])[0] if v is not None else "" for v, k in zip(values, keys))

    lines = ["Our system, saved ($\\uparrow$) & "
             + row([retrained[y] for y in years], [("system", "system", "saved", y) for y in years]) + " \\\\"]
    for a, m, label in models:
        r = pick[(a, m)]
        lines.append(f"\\addlinespace\n\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{label}}}}} \\\\")
        for key, kind, title in [("frozen_saved", "frozen saved", "\\quad Frozen, saved ($\\uparrow$)"),
                                 ("refit_saved", "retrained saved", "\\quad Retrained, saved ($\\uparrow$)"),
                                 ("cost", "loss", "\\quad Loss from freezing ($\\downarrow$)")]:
            lines.append(title + " & " + row([r.get(f"{key}_{y}") for y in years], [(a, m, kind, y) for y in years])
                         + " \\\\")
    return "\n".join(lines) + "\n"


def write_latex():
    tables = ROOT / "docs/final_report/tables"
    tables.mkdir(parents=True, exist_ok=True)
    for name in ["booking", "travel_day"]:
        (tables / f"all_methods_{name}.tex").write_text(latex_rows(name))
    (tables / "module2_by_quarter.tex").write_text(module2_rows())
    (tables / "module2_sweep_08.tex").write_text(sweep_rows("lightgbm trial 08"))
    (tables / "module2_configs.tex").write_text(config_rows())
    (tables / "module2_by_year.tex").write_text(by_year_rows())
    figures = ROOT / "docs/final_report/figures"  # Module 2 figure, drawn by temporal_frozen.py
    for src in [ROOT / "results/ml_v2/temporal/frozen_vs_retrained.pdf"]:
        shutil.copy(src, figures / src.name)


if __name__ == "__main__":
    import sys
    if "--latex" not in sys.argv:
        all_methods()
    write_latex()
