"""Temporal shift, part 2: the same booking configurations frozen at many anchor quarters.

    python scripts/temporal_sweep.py        # -> results/ml_v2/temporal/sweep/ (about 1 hour from scratch)

Run after scripts/temporal_frozen.py, whose two cached models (Tweedie default frozen at 2023Q1, trial 08 frozen at
2024Q1) are reused. Each frozen model is fit once for its anchor quarter exactly as the matrix did (checked against
the matrix on that quarter), never refit, and scored on every test quarter from max(anchor, 2023Q1) to 2026Q2. Its
inputs (lagged reliability histories and the like) keep updating, as they would in use. Cost of freezing = frozen
regret minus the same configuration refit every quarter (matrix units), with paired day-bootstrap 95% intervals.

Three questions:
  anchors  - trial 08 (5-year window) at 2021Q1-2024Q1 and trial 07 (2-year window) at 2021Q1-2024Q1. Anchors up to
             2022Q2 were early-stopped on COVID-period data (2020-2021); 2022Q1 and 2022Q3 are left out because
             most fits there stopped after one tree (all seven in 2022Q1; four of seven in 2022Q3, trial 07
             among them, while trial 08 had 14 trees).
  configs  - every shortlisted LightGBM configuration frozen at 2024Q1 (target, window and settings differ).
  swap     - trial 08 frozen at 2023Q1 and the Tweedie default frozen at 2024Q1 (the two original anchors swapped).
Fitted models and units are cached under sweep/models and sweep/units (gitignored); summary.json and sweep.csv
hold the results and anchor_sweep.{pdf,png} the figure.
"""
from __future__ import annotations

import importlib.util
import json
import multiprocessing
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("temporal_frozen", ROOT / "scripts" / "temporal_frozen.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
R, rolling = T.R, T.rolling
OUT = T.OUT / "sweep"
T08, T07, TWD = "lightgbm trial 08", "lightgbm trial 07", "lightgbm tweedie default params"
CONFIGS = [T08, "lightgbm trial 03", T07, "lightgbm trial 16", "lightgbm default params",
           "lightgbm tweedie trial 06", TWD]
COMBOS = ([(a, T08) for a in ["2021Q1", "2021Q2", "2021Q4", "2022Q2", "2022Q4", "2023Q1", "2024Q1"]]
          + [(a, T07) for a in ["2021Q1", "2022Q2", "2023Q1", "2024Q1"]]
          + [("2024Q1", c) for c in CONFIGS if c not in (T08, T07)] + [("2023Q1", TWD)])
# fitted by temporal_frozen.py: (anchor, configuration) -> its cache key there
FROM_FROZEN = {("2023Q1", TWD): "2023Q1", ("2024Q1", T08): "2024Q1"}
COVID = (pd.Timestamp("2020-03-01"), pd.Timestamp("2022-01-01"))


def slug(anchor, name):
    return f"{anchor}_{name.replace(' ', '_')}"


def fit(anchor, name):
    if (anchor, name) in FROM_FROZEN:
        return pickle.loads((T.OUT / "models" / f"{FROM_FROZEN[anchor, name]}.pkl").read_bytes())
    path = OUT / "models" / f"{slug(anchor, name)}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    spec = T.specs()[name]
    fold = rolling.Fold(anchor, "booking", train_years=spec.get("train_years", 3.0), floor=True)
    test, cal, methods, models = R.methods_for_fold(fold, {name: spec}, with_baselines=False, keep_models=True)
    rows, _ = R.score(test, cal, "booking", methods, anchor)
    theirs = pd.read_csv(T.MATRIX / f"{anchor}.csv").set_index("method").loc[name, T.COL]
    assert abs(rows[0][T.COL] - theirs) < 1e-4, f"{anchor} {name}: {rows[0][T.COL]} vs matrix {theirs}"
    print(f"fit {anchor} {name}: {getattr(models[name], 'best_iteration', None)} trees, "
          f"regret {rows[0][T.COL]:.3f} (matrix {theirs:.3f})", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(models[name]))
    return models[name]


def fit_one(combo):
    fit(*combo)
    return combo


def unit_path(anchor, name, q):
    if (anchor, name) in FROM_FROZEN:
        return T.OUT / "frozen_units" / FROM_FROZEN[anchor, name] / f"{q}.parquet"
    return OUT / "units" / slug(anchor, name) / f"{q}.parquet"


def test_quarters(anchor):
    return [q for q in T.TEST if q >= anchor]


def score(job):
    q, todo = job
    p = pd.Period(q, "Q")
    test = rolling.load_frame("booking", p.start_time, (p + 1).start_time)
    dep = R.departure_minutes(test).to_numpy()
    methods = {slug(a, n): (R.predict(T.specs()[n], fit(a, n), test, "booking") + 1e-9 * dep, None)
               for a, n in todo}  # same tie-break as the matrix
    _, units = R.score(test, {}, "booking", methods, q)
    for a, n in todo:
        path = unit_path(a, n, q)
        path.parent.mkdir(parents=True, exist_ok=True)
        u = units[slug(a, n)][["flight_date"] + R.BOOKING_UNIT_COLUMNS]
        if (a, n) in FROM_FROZEN:  # temporal_frozen's cache: keep its schema
            u = u.assign(method=f"frozen {FROM_FROZEN[a, n]}")
        u.to_parquet(path, index=False)
    print(f"{q}: scored {len(todo)}", flush=True)
    return q


def overlap(start, end):
    return max((min(end, COVID[1]) - max(start, COVID[0])).days, 0) / (end - start).days


def describe(anchor, name, model):
    f = rolling.Fold(anchor, "booking", train_years=T.specs()[name].get("train_years", 3.0), floor=True)
    d = f.describe()
    return {"fit": d["fit"], "early_stopping": d["calibration"], "trees": int(model.booster.num_trees()),
            "covid_share_of_fit": round(overlap(f.fit_start, f.calibration_start), 3),
            "early_stopping_in_covid": round(overlap(f.calibration_start, f.labels_end), 3)}


def _matrix_units():
    """quarter -> {method: units} for the on-time rate and every configuration in COMBOS (filtered once)."""
    keep = {T.ON_TIME} | {n for _, n in COMBOS}
    out = {}
    for q in T.TEST:
        m = pd.read_parquet(T.MATRIX / f"{q}_units.parquet", columns=["flight_date", T.COL, "method"])
        m["method"] = m.method.astype(str)
        out[q] = {k: g[["flight_date", T.COL]] for k, g in m[m.method.isin(keep)].groupby("method")}
    return out


def summarize_one(args):
    (anchor, name), refit_units = args
    per = {}
    for q in test_quarters(anchor):
        u = {"frozen": pd.read_parquet(unit_path(anchor, name, q), columns=["flight_date", T.COL]),
             "refit": refit_units[q][name], "on-time": refit_units[q][T.ON_TIME]}
        assert len({len(v) for v in u.values()}) == 1, (anchor, name, q)
        per[q] = u
    groups = {y: [q for q in per if q.startswith(y)] for y in ["2023", "2024", "2025", "2026"]}
    groups.update({"all": list(per), "from2024": [q for q in per if q >= "2024Q1"]})
    row = {"anchor": anchor, "model": name, **describe(anchor, name, fit(anchor, name))}
    for g, qs in groups.items():
        if not qs:
            continue
        u = {k: pd.concat([per[q][k] for q in qs]) for k in ["frozen", "refit", "on-time"]}
        mean = {k: float(v[T.COL].mean()) for k, v in u.items()}
        ci = T.day_bootstrap(u, reference="refit", column=T.COL)["frozen"]
        ci_ot = T.day_bootstrap(u, reference="on-time", column=T.COL)
        row[f"cost_{g}"] = [round(mean["frozen"] - mean["refit"], 3), round(ci["diff_ci_low"], 3),
                            round(ci["diff_ci_high"], 3)]
        for k in ["frozen", "refit"]:
            row[f"{k}_saved_{g}"] = [round(mean["on-time"] - mean[k], 3), round(-ci_ot[k]["diff_ci_high"], 3),
                                     round(-ci_ot[k]["diff_ci_low"], 3)]
    print(anchor, name, "cost from 2024:", row["cost_from2024"], flush=True)
    return row


def summarize():
    matrix = _matrix_units()
    jobs = [((a, n), {q: {k: matrix[q][k] for k in (n, T.ON_TIME)} for q in test_quarters(a)}) for a, n in COMBOS]
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn")) as ex:
        rows = list(ex.map(summarize_one, jobs))
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1, default=float))
    flat = pd.DataFrame([{k: (v[0] if isinstance(v, list) else v) for k, v in r.items()} for r in rows])
    flat.to_csv(OUT / "sweep.csv", index=False)
    return rows


def figure(rows):
    """Cost of freezing over 2024Q1-2026Q2 by anchor quarter, trial 08 and trial 07, with 95% intervals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": ["DejaVu Sans"]})
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    when = lambda a: pd.Period(a, "Q").start_time.year + (pd.Period(a, "Q").quarter - 1) / 4
    ax.axvspan(when("2021Q1") - 0.15, when("2022Q2") + 0.15, color="#f2efe6", lw=0, zorder=0)
    ax.text(when("2021Q1") - 0.1, 0.98, "Early stopping\non COVID data", fontsize=6.3, color="#5b6472",
            va="top")
    ax.axhline(0, color="#8a8a85", lw=0.8)
    for name, label, color, dx in [(T08, "Trial 08, 5-year window (deployed)", "#2a78d6", -0.03),
                                   (T07, "Trial 07, 2-year window", "#eb6834", 0.03)]:
        r = sorted([r for r in rows if r["model"] == name], key=lambda r: r["anchor"])
        x = np.array([when(r["anchor"]) for r in r]) + dx
        y = np.array([r["cost_from2024"][0] for r in r])
        lo = y - np.array([r["cost_from2024"][1] for r in r])
        hi = np.array([r["cost_from2024"][2] for r in r]) - y
        ax.errorbar(x, y, yerr=[lo, hi], color=color, lw=1.4, marker="o", ms=3.2, capsize=1.8, elinewidth=0.9,
                    label=label)
    ax.set_xticks([2021, 2022, 2023, 2024], ["2021", "2022", "2023", "2024"])
    ax.set_xlabel("Quarter the model was fit and frozen")
    ax.set_ylabel("Cost of freezing, minutes per trip\n(2024 Q1–2026 Q2)")
    ax.set_ylim(-0.1, 1.45)
    ax.grid(axis="y", color="#e6e6e1", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=6.3, handlelength=1.8, borderaxespad=0.1)
    fig.tight_layout(pad=0.3)
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"anchor_sweep.{ext}", dpi=250, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CWZZ_THREADS", "5")
    need = [c for c in COMBOS if c not in FROM_FROZEN and not (OUT / "models" / f"{slug(*c)}.pkl").exists()]
    ctx = multiprocessing.get_context("spawn")  # forked children of a LightGBM/DuckDB process can hang
    if need:
        with ProcessPoolExecutor(min(len(need), 6), mp_context=ctx) as ex:
            list(ex.map(fit_one, need))
    jobs = [(q, todo) for q in T.TEST
            if (todo := [c for c in COMBOS if q >= c[0] and not unit_path(*c, q).exists()])]
    if jobs:
        with ProcessPoolExecutor(min(6, len(jobs)), mp_context=ctx) as ex:
            list(ex.map(score, jobs))
    figure(summarize())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--figure":
        figure(json.loads((OUT / "summary.json").read_text()))
    else:
        main()
