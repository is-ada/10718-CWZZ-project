"""Temporal shift: the booking model retrained every quarter vs. the same model frozen.

    python scripts/temporal_frozen.py            # -> results/ml_v2/temporal/ (about 15 minutes)

Retrained: Part 1's choice for each test quarter, refit and re-selected every quarter on outcomes already
published (results/ml_v2/frames_booking.csv; its units are in results/ml_v2/matrix/booking).
Frozen: the model Part 1 chose for an anchor quarter, fit once for that quarter exactly as in the matrix
and never refit. Its inputs (lagged on-time histories and the like) keep updating, as they would in use.
Three anchors: 2022Q1; 2023Q1, the first test quarter (where frozen and retrained are the same model); and
2024Q1, the deployed configuration (binary LightGBM trial 08), which Part 1 re-selected in every quarter from
2024Q1 on, so there frozen and retrained differ only in refitting. Each anchor is scored from its own quarter on.
Refit: the anchor's configuration refit every quarter (matrix units), so frozen minus refit is the cost of
not refitting that same model. On-time rate: "A1 published on-time %", the current-practice baseline.
For each test quarter 2023Q1-2026Q2: mean regret (minutes per trip) and day-bootstrap 95% intervals.
Fitted models and per-quarter units are cached under results/ml_v2/temporal/ (gitignored).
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
sys.path.insert(0, str(ROOT / "src"))
spec_ = importlib.util.spec_from_file_location("run_ml", ROOT / "scripts" / "run_ml.py")
R = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(R)
from flight_delay import rolling  # noqa: E402
from flight_delay.evaluation import day_bootstrap  # noqa: E402

OUT = ROOT / "results/ml_v2/temporal"
MATRIX = ROOT / "results/ml_v2/matrix/booking"
ANCHORS = ["2022Q1", "2023Q1", "2024Q1"]
TEST = [str(q) for q in pd.period_range("2023Q1", "2026Q2", freq="Q")]
ON_TIME = "A1 published on-time %"
COL = "minutes_regret"
WORKERS = 4


def log(msg):
    print(msg, flush=True)


def part1_picks():
    """quarter -> the model Part 1 selected for it (retrained and re-selected every quarter)."""
    f = pd.read_csv(ROOT / "results/ml_v2/frames_booking.csv")
    f = f[(f.role == "ML (selected)") & (f.reference == "best baseline (selected)")]
    return dict(p.split("=", 1) for s in f.picks for p in s.split(";"))


def specs():
    return json.loads((ROOT / "results/ml_v2/candidates_booking.json").read_text())["candidates"]


def frozen_model(anchor, name):
    """Fit ``name`` once for ``anchor`` as the matrix did; check it reproduces the matrix on that quarter."""
    path = OUT / "models" / f"{anchor}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    spec = specs()[name]
    fold = rolling.Fold(anchor, "booking", train_years=spec.get("train_years", 3.0), floor=True)
    test, cal, methods, models = R.methods_for_fold(fold, {name: spec}, with_baselines=False, keep_models=True)
    rows, _ = R.score(test, cal, "booking", methods, anchor)
    ours = rows[0][COL]
    theirs = pd.read_csv(MATRIX / f"{anchor}.csv").set_index("method").loc[name, COL]
    assert abs(ours - theirs) < 1e-4, f"{anchor} {name}: refit gives {ours}, the matrix has {theirs}"
    log(f"frozen {anchor} = {name}: {getattr(models[name], 'best_iteration', None)} trees, "
        f"regret {ours:.3f} on {anchor} (matrix {theirs:.3f})")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(models[name]))
    return models[name]


def frozen_units(q, frozen):
    """Units of every frozen model scored on quarter ``q`` (anchors up to ``q``), cached per anchor."""
    out, todo = [], {}
    legacy = OUT / "frozen_units" / f"{q}.parquet"  # first run: one file per quarter, both early anchors
    old = pd.read_parquet(legacy) if legacy.exists() else None
    for anchor, (name, model) in frozen.items():
        if q < anchor:
            continue
        path = OUT / "frozen_units" / anchor / f"{q}.parquet"
        if not path.exists() and old is not None and (old.method == f"frozen {anchor}").any():
            path.parent.mkdir(parents=True, exist_ok=True)
            old[old.method == f"frozen {anchor}"].to_parquet(path, index=False)
        if path.exists():
            out.append(pd.read_parquet(path))
        else:
            todo[anchor] = (name, model)
    if todo:
        p = pd.Period(q, "Q")
        test = rolling.load_frame("booking", p.start_time, (p + 1).start_time)
        dep = R.departure_minutes(test).to_numpy()
        methods = {}
        for anchor, (name, model) in todo.items():
            s = R.predict(specs()[name], model, test, "booking")
            methods[f"frozen {anchor}"] = (s + 1e-9 * dep, None)  # same tie-break as the matrix
        _, units = R.score(test, {}, "booking", methods, q)
        for m, u in units.items():
            U = u[["flight_date"] + R.BOOKING_UNIT_COLUMNS].assign(method=m)
            path = OUT / "frozen_units" / m.split()[-1] / f"{q}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            U.to_parquet(path, index=False)
            out.append(U)
        log(f"{q}: frozen units done ({', '.join(todo)})")
    return pd.concat(out, ignore_index=True)


def score_quarter(args):
    q, frozen = args
    frozen_units(q, frozen)
    return q


def pool(by_quarter, quarters):
    """Units of the methods scored in every one of ``quarters``, concatenated."""
    common = set.intersection(*[set(by_quarter[q]) for q in quarters])
    return {k: pd.concat([by_quarter[q][k] for q in quarters], ignore_index=True)
            for k in by_quarter[quarters[0]] if k in common}


def interval(units, reference):
    ci = day_bootstrap(units, reference=reference, column=COL)
    return {m: (float(u[COL].mean()), ci[m]) for m, u in units.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    picks = part1_picks()
    frozen = {a: (picks[a], frozen_model(a, picks[a])) for a in ANCHORS}
    todo = [q for q in TEST if any(q >= a and not (OUT / "frozen_units" / a / f"{q}.parquet").exists()
                                   for a in ANCHORS)]
    if todo:
        os.environ.setdefault("CWZZ_THREADS", "8")
        # spawn, not fork: forked children of a process that has run LightGBM/DuckDB threads hang
        with ProcessPoolExecutor(min(WORKERS, len(todo)), mp_context=multiprocessing.get_context("spawn")) as ex:
            list(ex.map(score_quarter, [(q, frozen) for q in todo]))
    rows, by_quarter = [], {}
    for q in TEST:
        m = pd.read_parquet(MATRIX / f"{q}_units.parquet", columns=["flight_date", COL, "method"])
        m = m[m.method.astype(str).isin([picks[q], ON_TIME] + [picks[a] for a in ANCHORS])]
        units = {"retrained": m[m.method.astype(str) == picks[q]], "on-time rate": m[m.method.astype(str) == ON_TIME]}
        f = frozen_units(q, frozen)
        for a in ANCHORS:
            if q >= a:
                units[f"frozen {a}"] = f[f.method == f"frozen {a}"]
                units[f"refit {a}"] = m[m.method.astype(str) == picks[a]]
        assert len({len(u) for u in units.values()}) == 1, f"{q}: methods score different numbers of sets"
        by_quarter[q] = {k: u[["flight_date", COL]] for k, u in units.items()}
        vs_retrained, vs_on_time = interval(units, "retrained"), interval(units, "on-time rate")
        for k in units:
            mean, ci = vs_retrained[k]
            row = {"quarter": q, "method": k, "model": picks[q] if k == "retrained" else
                   picks[k.split()[-1]] if k.startswith(("frozen", "refit")) else ON_TIME,
                   "sets": len(units[k]), "regret": mean, "ci_low": ci["ci_low"], "ci_high": ci["ci_high"]}
            for ref, res in [("retrained", vs_retrained), ("on_time", vs_on_time)]:
                c = res[k][1]
                if "diff_ci_low" in c:
                    row.update({f"diff_vs_{ref}": mean - res["retrained" if ref == "retrained" else "on-time rate"][0],
                                f"diff_vs_{ref}_ci_low": c["diff_ci_low"], f"diff_vs_{ref}_ci_high": c["diff_ci_high"]})
            rows.append(row)
        log(f"{q}: " + ", ".join(f"{k} {v[0]:.2f}" for k, v in vs_retrained.items()))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "frozen_vs_retrained.csv", index=False)
    summary = {"test_quarters": TEST, "anchors": {a: picks[a] for a in ANCHORS},
               "retrained_picks": {q: picks[q] for q in TEST}}
    # Pooled over 2023Q1-2026Q2 (anchors scored in every quarter), and over 2024Q1-2026Q2 (all anchors).
    for key, quarters in [("pooled", TEST), ("pooled_from_2024Q1", [q for q in TEST if q >= "2024Q1"])]:
        units = pool(by_quarter, quarters)
        summary[key] = {}
        for ref, name in [("retrained", "retrained"), ("on_time", "on-time rate")]:
            for k, (mean, ci) in interval(units, name).items():
                entry = summary[key].setdefault(k, {"regret": round(mean, 3), "ci": [round(ci["ci_low"], 3),
                                                                                     round(ci["ci_high"], 3)]})
                if "diff_ci_low" in ci:
                    entry[f"diff_vs_{ref}"] = [round(mean - float(units[name][COL].mean()), 3),
                                               round(ci["diff_ci_low"], 3), round(ci["diff_ci_high"], 3)]
    # Minutes saved per trip against the on-time rate, and lost by not refitting, pooled by test year
    # (2026: first half).
    by_year, lost, stale, reselect = {}, {}, {}, {}
    for year in sorted({q[:4] for q in TEST}):
        u = pool(by_quarter, [q for q in TEST if q.startswith(year)])
        for k, (mean, ci) in interval(u, "on-time rate").items():
            if k != "on-time rate":
                saved = float(u["on-time rate"][COL].mean()) - mean
                by_year.setdefault(k, {})[year] = [round(saved, 2), round(-ci["diff_ci_high"], 2),
                                                   round(-ci["diff_ci_low"], 2)]
        for k, (mean, ci) in interval(u, "retrained").items():
            if k.startswith("frozen"):
                lost.setdefault(k, {})[year] = [round(mean - float(u["retrained"][COL].mean()), 2),
                                                round(ci["diff_ci_low"], 2), round(ci["diff_ci_high"], 2)]
        for k, (mean, ci) in interval(u, "retrained").items():  # re-selection vs keeping the anchor's configuration
            if k.startswith("refit"):
                reselect.setdefault(k, {})[year] = [round(mean - float(u["retrained"][COL].mean()), 2),
                                                    round(ci["diff_ci_low"], 2), round(ci["diff_ci_high"], 2)]
        for a in ANCHORS:  # cost of not refitting the anchor's own configuration
            if f"frozen {a}" in u:
                pair = {k: u[k] for k in [f"frozen {a}", f"refit {a}"]}
                mean, ci = interval(pair, f"refit {a}")[f"frozen {a}"]
                stale.setdefault(f"frozen {a}", {})[year] = [round(mean - float(u[f"refit {a}"][COL].mean()), 2),
                                                             round(ci["diff_ci_low"], 2), round(ci["diff_ci_high"], 2)]
    summary["saved_vs_on_time_by_year"] = by_year
    summary["frozen_minus_retrained_by_year"] = lost
    summary["frozen_minus_refit_same_config_by_year"] = stale
    summary["refit_same_config_minus_retrained_by_year"] = reselect
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    wide = df.pivot(index="quarter", columns="method", values="regret")
    log(wide.round(2).to_string())
    for key in ["pooled", "pooled_from_2024Q1", "saved_vs_on_time_by_year", "frozen_minus_retrained_by_year",
                "frozen_minus_refit_same_config_by_year", "refit_same_config_minus_retrained_by_year"]:
        log(key + ": " + json.dumps(summary[key], indent=1))
    figure(df)


def figure(df):
    """The presentation's chart at report size: the retrained system vs the 2023Q1 model frozen, by test quarter,
    minutes saved per trip against the on-time rate with 95% intervals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    muted, grid, zero = "#5b6472", "#e3e6ea", "#9aa1ab"
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 8,
                         "axes.edgecolor": zero, "axes.labelcolor": muted, "xtick.color": muted,
                         "ytick.color": muted, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.6, "xtick.major.size": 0, "ytick.major.size": 0})
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    x = np.arange(len(TEST))
    ax.axhline(0, color=zero, lw=0.9, zorder=1)
    ax.text(-0.25, -0.45, "no better than picking by on-time rate", color=muted, fontsize=6.5, va="top")
    for method, label, color in [("retrained", "Retrained every quarter", "#2a78d6"),
                                 ("frozen 2023Q1", "Frozen at 2023 Q1", "#eb6834")]:
        d = df[df.method == method].set_index("quarter").loc[TEST]
        ax.fill_between(x, -d.diff_vs_on_time_ci_high, -d.diff_vs_on_time_ci_low, color=color, alpha=0.16, lw=0,
                        zorder=2)
        ax.plot(x, -d.diff_vs_on_time, color=color, lw=1.6, marker="o", ms=3, zorder=3, label=label)
    ax.set_xticks(x, [f"Q1\n{q[:4]}" if q.endswith("Q1") else q[4:] for q in TEST], fontsize=7)
    ax.set_ylabel("Minutes saved per trip\nvs. picking by on-time rate")
    ax.set_ylim(-1.3, 2.4)
    ax.yaxis.grid(True, color=grid, lw=0.6, zorder=0)
    ax.legend(frameon=False, loc="lower right", fontsize=7, handlelength=1.8, borderaxespad=0.1)
    fig.tight_layout(pad=0.3)
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"frozen_vs_retrained.{ext}", dpi=250, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--figure":  # redraw from frozen_vs_retrained.csv
        figure(pd.read_csv(OUT / "frozen_vs_retrained.csv"))
    else:
        main()
