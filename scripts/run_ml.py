"""Initial ML solution: tune, select and test models against the re-run baselines.

    python scripts/run_ml.py tune   --horizon travel_day   # stage 1: random search on one fold
    python scripts/run_ml.py select --horizon travel_day   # stage 2: 2024 quarterly folds
    python scripts/run_ml.py test   --horizon travel_day   # frozen choice: 2025, 2026H1, 2022-23
    python scripts/run_ml.py legacy --horizon travel_day   # old single split (train<=2023, test 2025)

All stages score baselines and models with the same functions on the same rows.
Outputs go to results/ml/. Nothing in `tune`/`select` reads 2025+ flights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flight_delay import rolling  # noqa: E402
from flight_delay.baselines import (LogisticBaseline, departure_minutes, historical_frequency,  # noqa: E402
                                    weather_checklist_score)
from flight_delay.evaluation import (brier_scores, choice_sets, choice_top1, daily_precision_at, day_bootstrap,  # noqa: E402
                                     recall_at_fpr, threshold_for_fpr, warnings_at_threshold)
from flight_delay.models import LGBM, SklearnModel, model_matrix, target  # noqa: E402

OUT = ROOT / "results/ml"
FPR = 0.05
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def stable_uniform(ids, seed=718):
    return np.array([int(hashlib.sha256(f"{seed}:{i}".encode()).hexdigest()[:12], 16) / 16**12 for i in ids])


# --- methods ------------------------------------------------------------------

BASELINES = {
    "booking": ["A1 published on-time %", "A2 major-disruption frequency", "A3 earliest departure", "C logistic regression (baseline)"],
    "travel_day": ["A4 weather checklist, history ties", "A4b weather checklist, hash ties", "A1 published on-time %",
                   "A2 major-disruption frequency", "C logistic regression (baseline)"],
}


def baseline_scores(df, horizon, lr=None):
    """name -> (risk score: higher = riskier, probabilities or None). Ties folded into the score."""
    freq = historical_frequency(df)
    p_hist = freq.p_disrupted.to_numpy()
    dep = departure_minutes(df).to_numpy()
    out = {"A1 published on-time %": (freq.p_not_on_time.to_numpy() + 1e-9 * dep, None),
           "A2 major-disruption frequency": (p_hist + 1e-9 * dep, freq)}
    if horizon == "booking":
        out["A3 earliest departure"] = (dep + 1e-3 * p_hist, None)
    else:
        check = weather_checklist_score(df).to_numpy().astype(float)
        out["A4 weather checklist, history ties"] = (check + 0.999 * p_hist, None)
        out["A4b weather checklist, hash ties"] = (check + 0.999 * stable_uniform(df.flight_id), None)
    if lr is not None:
        probs = lr.predict(df)
        out["C logistic regression (baseline)"] = (probs.p_disrupted.to_numpy() + 1e-9 * dep, probs)
    return out


def fit_lr_baseline(fit, horizon):
    return LogisticBaseline(weather=horizon == "travel_day").fit(fit)


def make_model(spec):
    if spec["family"] == "lightgbm":
        return LGBM(spec.get("params"), n_estimators=spec.get("n_estimators", 3000),
                    early_stopping=spec.get("early_stopping", 100))
    return SklearnModel(spec["family"], **spec.get("params", {}))


def fit_model(spec, fit, calibration, horizon):
    rows = spec.get("fit_rows")
    if rows and len(fit) > rows:
        fit = fit.iloc[np.sort(np.random.default_rng(718).choice(len(fit), rows, replace=False))]
    known, y = target(fit)
    X = model_matrix(fit.loc[known], horizon, history_only=spec.get("history_only", False))
    kc, yc = target(calibration)
    Xc = model_matrix(calibration.loc[kc], horizon, history_only=spec.get("history_only", False))
    model = make_model(spec).fit(X, y, Xc, yc)
    return model


def predict(spec, model, df, horizon):
    return model.predict(model_matrix(df, horizon, history_only=spec.get("history_only", False)))


# --- scoring ------------------------------------------------------------------

RULES = {"recent": "last 91 labeled days", "last_year_quarter": "same quarter one year earlier",
         "last_year": "last 365 labeled days"}


def score(df, calibration_scores, horizon, methods, period):
    """methods: name -> (score on df, probabilities-or-None). Returns rows and decision units.

    Travel day: ``calibration_scores`` maps a threshold rule -> {"frame": window, name: scores}
    (a single such dict is the "recent" rule). The warning threshold of each rule is the 95th
    percentile of the method's scores on that window's non-disrupted flights."""
    rows, units = [], {}
    if horizon == "booking":
        dep = departure_minutes(df).to_numpy()
        sets = choice_sets(df, by_period=True)
        for name, (s, probs) in methods.items():
            summary, picks = choice_top1(sets, pd.Series(s, index=df.index).loc[sets.index], [(dep[df.index.get_indexer(sets.index)], True)])
            units[name] = picks.assign(period=period)
            row = {"period": period, "method": name, **summary}
            if probs is not None:
                row.update(_probability_scores(df, probs))
            rows.append(row)
    else:
        rules = {"recent": calibration_scores} if "frame" in calibration_scores else calibration_scores
        for name, (s, probs) in methods.items():
            model_metric, in_period = recall_at_fpr(df, s, FPR)
            row = {"period": period, "method": name, "recall_at_fpr5_in_period": model_metric["recall"],
                   "precision_at_fpr5_in_period": model_metric["precision"]}
            unit = in_period[["flight_date", "flight_id"]].assign(period=period, warned_in_period=in_period.warned.to_numpy())
            for rule, cal in rules.items():
                tau = threshold_for_fpr(cal["frame"], cal[name], FPR)
                summary, positives = warnings_at_threshold(df, s, tau)
                assert (positives.flight_id.to_numpy() == unit.flight_id.to_numpy()).all()
                tag = "" if rule == "recent" else f"{rule}::"
                row.update({f"{tag}{k}": v for k, v in summary.items()})
                unit[f"warned{'' if rule == 'recent' else '_' + rule}"] = positives.warned.to_numpy()
            units[name] = unit
            if probs is not None:
                row.update(_probability_scores(df, probs))
            rows.append(row)
    return rows, units


def _probability_scores(df, probs):
    if isinstance(probs, pd.DataFrame):
        p = probs["p_disrupted"].to_numpy()
    else:
        p = np.asarray(probs)
    known = df.disrupted.notna().to_numpy()
    y, q = df.disrupted.to_numpy()[known], np.clip(p[known], 1e-6, 1 - 1e-6)
    return {"disruption_brier": float(np.mean((q - y) ** 2)),
            "disruption_logloss": float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))}


def methods_for_fold(fold, specs, fit_rows_lr=1_000_000, with_baselines=True, fit_rows=2_000_000, keep_models=False,
                     threshold_rules=False):
    """Fit everything for one fold; return (test frame, calibration dict, methods, models)."""
    horizon = fold.horizon
    max_rows = max([fit_rows, fit_rows_lr] + [s.get("fit_rows", 0) for s in specs.values()])
    fraction = rolling.sample_fraction(fold, max_rows * 1.05)
    fit, calibration, test = rolling.fold_frames(fold, fit_sample=fraction)
    log(f"{fold.quarter} {horizon}: fit {len(fit):,} calibration {len(calibration):,} test {len(test):,}")
    windows = {"recent": calibration}
    if horizon == "travel_day" and threshold_rules:
        # threshold windows inside the fit window: only flights outside the fit sample
        windows["last_year_quarter"] = rolling.load_frame(horizon, *fold.last_year_quarter, exclude=fraction)
        windows["last_year"] = rolling.load_frame(horizon, *fold.last_labeled_year, exclude=fraction, sample=0.25, seed=719)
        log("  threshold windows: " + ", ".join(f"{k} {len(v):,}" for k, v in windows.items()))
    cals = {rule: {"frame": w} for rule, w in windows.items()}
    methods, models = {}, {}
    if with_baselines:
        lr = fit_lr_baseline(fit.iloc[:fit_rows_lr] if len(fit) > fit_rows_lr else fit, horizon)
        for name, (s, p) in baseline_scores(test, horizon, lr).items():
            methods[name] = (s, p)
        for rule, w in windows.items():
            for name, (s, _) in baseline_scores(w, horizon, lr).items():
                cals[rule][name] = s
    for name, spec in specs.items():
        t = time.time()
        model = fit_model(spec, fit, calibration, horizon)
        p = predict(spec, model, test, horizon)
        methods[name] = (p + 1e-9 * departure_minutes(test).to_numpy() if horizon == "booking" else p, p)
        for rule, w in windows.items():
            cals[rule][name] = predict(spec, model, w, horizon)
        log(f"  {name}: {time.time() - t:.0f}s" + (f", trees {model.best_iteration}" if hasattr(model, "best_iteration") else ""))
        if keep_models:
            models[name] = model
    return test, cals, methods, models


# --- stages -------------------------------------------------------------------

def search_space(rng, n):
    for i in range(n):
        yield {"family": "lightgbm", "train_years": float(rng.choice([1, 2, 3, 5])), "params": {
            "learning_rate": float(np.exp(rng.uniform(np.log(0.03), np.log(0.15)))),
            "num_leaves": int(np.exp(rng.uniform(np.log(15), np.log(511)))),
            "min_child_samples": int(np.exp(rng.uniform(np.log(20), np.log(5000)))),
            "feature_fraction": float(rng.uniform(0.4, 1.0)),
            "bagging_fraction": float(rng.uniform(0.5, 1.0)),
            "lambda_l2": float(np.exp(rng.uniform(np.log(1e-3), np.log(30)))),
            "cat_smooth": float(rng.uniform(1, 100))}}


def other_families():
    specs = {f"logistic C={c}": {"family": "logistic", "params": {"C": c}, "fit_rows": 500_000} for c in [0.01, 0.1, 1.0, 10.0]}
    for leaf in [50, 500]:
        for mf in [0.1, 0.3]:
            specs[f"random forest leaf={leaf} max_features={mf}"] = {
                "family": "forest", "params": {"n_estimators": 150, "min_samples_leaf": leaf, "max_features": mf}, "fit_rows": 500_000}
    for hidden, alpha in [((64,), 1e-4), ((128, 64), 1e-4), ((256, 128), 1e-3)]:
        specs[f"mlp {hidden} alpha={alpha}"] = {"family": "mlp", "params": {"hidden": hidden, "alpha": alpha}, "fit_rows": 500_000}
    specs["lightgbm default params"] = {"family": "lightgbm", "train_years": 3.0, "params": {}}
    specs["lightgbm default, history-only features"] = {"family": "lightgbm", "train_years": 3.0, "params": {}, "history_only": True}
    return specs


def validation_sample(horizon):
    """2024 flights on a hashed 30% of routes (whole choice sets are kept)."""
    parts = []
    for q in rolling.VALIDATION_QUARTERS:
        f = rolling.Fold(q, horizon)
        df = rolling.load_frame(horizon, f.test_start, f.test_end)
        route = stable_uniform((df.origin.astype(str) + "|" + df.destination.astype(str)).unique())
        keep = dict(zip((df.origin.astype(str) + "|" + df.destination.astype(str)).unique(), route < 0.3))
        parts.append(df[(df.origin.astype(str) + "|" + df.destination.astype(str)).map(keep)])
    return pd.concat(parts, ignore_index=True)


def tune(args):
    """Stage 1: one tuning fold (models built as for 2024Q1), scored on the 2024 route sample."""
    horizon = args.horizon
    out = OUT / f"tuning_{horizon}.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame()
    valid = validation_sample(horizon)
    log(f"validation sample {len(valid):,} flights")
    specs = {f"lightgbm trial {i:02d}": s for i, s in enumerate(search_space(np.random.default_rng(718), args.trials))}
    specs.update(other_families())
    specs = dict(sorted(specs.items(), key=lambda kv: kv[1].get("train_years", 3.0)))
    caches, rows = {}, done.to_dict("records")
    for name, spec in specs.items():
        if len(done) and name in set(done.method):
            continue
        years = spec.get("train_years", 3.0)
        if years not in caches:
            caches.clear()
            fold = rolling.Fold("2024Q1", horizon, train_years=years)
            fit = rolling.load_frame(horizon, fold.fit_start, fold.calibration_start,
                                     sample=rolling.sample_fraction(fold, 2_100_000))
            calibration = rolling.load_frame(horizon, fold.calibration_start, fold.labels_end)
            caches[years] = (fit.iloc[:2_000_000], calibration)
            log(f"train_years={years}: fit {len(caches[years][0]):,}")
        fit, calibration = caches[years]
        t = time.time()
        model = fit_model(spec, fit, calibration, horizon)
        p = predict(spec, model, valid, horizon)
        pc = predict(spec, model, calibration, horizon)
        method = {name: (p + 1e-9 * departure_minutes(valid).to_numpy() if horizon == "booking" else p, p)}
        r, _ = score(valid, {"frame": calibration, name: pc}, horizon, method, "2024 route sample")
        r[0].update(spec=json.dumps(spec), seconds=time.time() - t, trees=getattr(model, "best_iteration", None))
        rows.append(r[0])
        log(f"{name}: " + ", ".join(f"{k}={r[0][k]:.4f}" for k in ["picked_disruption_rate", "recall_at_fpr5_in_period", "disruption_brier"] if k in r[0]))
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    # baselines on the same sample, for reference
    fold = rolling.Fold("2024Q1", horizon)
    fit = rolling.load_frame(horizon, fold.fit_start, fold.calibration_start, sample=rolling.sample_fraction(fold, 1_050_000))
    calibration = rolling.load_frame(horizon, fold.calibration_start, fold.labels_end)
    lr = fit_lr_baseline(fit.iloc[:1_000_000], horizon)
    cal = {"frame": calibration, **{k: v[0] for k, v in baseline_scores(calibration, horizon, lr).items()}}
    r, _ = score(valid, cal, horizon, baseline_scores(valid, horizon, lr), "2024 route sample")
    rows = [x for x in rows if x["method"] not in BASELINES[horizon]] + r
    pd.DataFrame(rows).to_csv(out, index=False)


def objective(horizon):
    return ("picked_disruption_rate", True) if horizon == "booking" else ("recall_at_fpr5_in_period", False)


def candidates(horizon):
    """Top-3 LightGBM trials plus the best configuration of every other family (from stage 1)."""
    t = pd.read_csv(OUT / f"tuning_{horizon}.csv").dropna(subset=["spec"])
    key, ascending = objective(horizon)
    t = t.sort_values(key, ascending=ascending)
    t["family"] = t.spec.map(lambda s: json.loads(s)["family"])
    picks = pd.concat([t[t.method.str.startswith("lightgbm trial")].head(3),
                       t[~t.method.str.startswith("lightgbm trial")].groupby("family").head(1)])
    return {m: json.loads(s) for m, s in zip(picks.method, picks.spec)}


def run_folds(quarters, horizon, specs, tag, save_predictions=False, threshold_rules=False):
    rows, units, preds = [], {}, []
    years = sorted({s.get("train_years", 3.0) for s in specs.values()} | {3.0})
    for q in quarters:
        keep = None
        # one fold load per distinct training window; baselines use the 3-year window
        for y in years:
            group = {k: s for k, s in specs.items() if s.get("train_years", 3.0) == y}
            fold = rolling.Fold(q, horizon, train_years=y)
            test, cal, methods, _ = methods_for_fold(fold, group, with_baselines=(y == 3.0), threshold_rules=threshold_rules)
            r, u = score(test, cal, horizon, methods, q)
            rows += r
            for k, v in u.items():
                units.setdefault(k, []).append(v)
            if save_predictions:
                if keep is None:
                    keep = test[["flight_id", "flight_date", "origin", "destination", "carrier", "departure_hour",
                                 "scheduled_departure_hhmm", "origin_is_core", "destination_is_core",
                                 "history_flight_n_flights", "disrupted"]].copy()
                    if horizon == "travel_day":
                        keep["checklist"] = weather_checklist_score(test).to_numpy()
                assert (keep.flight_id.to_numpy() == test.flight_id.to_numpy()).all()
                for k, (sc, _) in methods.items():
                    keep[k] = np.asarray(sc, dtype="float64")  # float32 would erase the departure-time tie-break
                    if horizon == "travel_day":
                        for rule, c in cal.items():
                            keep[f"tau::{rule}::{k}"] = threshold_for_fpr(c["frame"], c[k], FPR)
            pd.DataFrame(rows).to_csv(OUT / f"{tag}_{horizon}_folds.csv", index=False)
        if save_predictions:
            preds.append(keep.assign(quarter=q))
    return pd.DataFrame(rows), {k: pd.concat(v) for k, v in units.items()}, preds


def pooled(units, horizon, reference):
    """Pooled decision metric with day-bootstrap intervals (and the paired difference vs reference).

    Booking: disruption rate of the picked flights. Travel day: recall at the pre-set threshold
    (task metric) and recall at a 5% false-alarm rate set within each quarter (model metric)."""
    first = next(iter(units.values()))
    columns = ["disrupted"] if horizon == "booking" else [c for c in first.columns if c.startswith("warned")]
    rows = {name: {"method": name, "units": len(u)} for name, u in units.items()}
    for col in columns:
        tag = "" if col in ("disrupted", "warned") else col.removeprefix("warned_") + "_"
        ci = day_bootstrap(units, reference=reference, column=col)
        for name, u in units.items():
            rows[name][f"{tag}value"] = float(u[col].mean())
            rows[name].update({f"{tag}{k}": v for k, v in ci[name].items()})
    return pd.DataFrame(rows.values())


def select(args):
    horizon = args.horizon
    specs = candidates(horizon)
    log(f"stage 2 candidates: {list(specs)}")
    folds, units, _ = run_folds(rolling.VALIDATION_QUARTERS, horizon, specs, "selection")
    ref = BASELINES[horizon][0] if horizon == "travel_day" else "A1 published on-time %"
    summary = pooled(units, horizon, ref)
    summary.to_csv(OUT / f"selection_{horizon}_pooled.csv", index=False)
    key, ascending = objective(horizon)
    # travel day: choose on the model metric (in-period 5% false-alarm point, pooled over the four
    # quarters); recall at the pre-set threshold also moves with threshold drift, so it is not used.
    column = "value" if horizon == "booking" else "in_period_value"
    ml = summary[summary.method.isin(specs)].sort_values(column, ascending=ascending)
    final = ml.iloc[0].method
    (OUT / f"final_{horizon}.json").write_text(json.dumps({"name": final, "spec": specs[final],
                                                           "selected_on": "2024 quarterly folds, pooled " + key}, indent=2))
    log(f"selected {final}")
    print(summary.to_string())


def choose_threshold_rule(folds, name):
    """Pre-registered rule choice, from the 2024 folds only: the threshold window whose realized
    false-alarm rate for the final model is closest to the 5% target (mean absolute deviation over
    the four quarters)."""
    f = folds[folds.method == name]
    deviation = {rule: float((f[("" if rule == "recent" else rule + "::") + "false_alarm_rate"] - FPR).abs().mean())
                 for rule in RULES}
    return min(deviation, key=deviation.get), deviation


def test(args):
    horizon = args.horizon
    final = json.loads((OUT / f"final_{horizon}.json").read_text())
    name = "ML: " + final["name"]
    specs = {name: final["spec"]}
    ref = BASELINES[horizon][0] if horizon == "travel_day" else "A1 published on-time %"
    rules = horizon == "travel_day"
    if rules:  # choose the warning-threshold window on 2024 before any 2025 quarter is scored
        folds, units, _ = run_folds(rolling.VALIDATION_QUARTERS, horizon, specs, "validation_final", threshold_rules=True)
        pooled(units, horizon, ref).assign(period="2024").to_csv(OUT / f"validation_final_{horizon}_pooled_2024.csv", index=False)
        rule, deviation = choose_threshold_rule(folds, name)
        (OUT / f"threshold_rule_{horizon}.json").write_text(json.dumps(
            {"rule": rule, "description": RULES[rule], "mean_abs_deviation_from_5pct_2024": deviation}, indent=2))
        log(f"threshold rule: {rule} {deviation}")
    for tag, quarters, save in [("test", rolling.TEST_QUARTERS + rolling.RECENT_QUARTERS, True),
                                ("backtest", rolling.BACKTEST_QUARTERS, False)]:
        if tag == "backtest" and args.skip_backtest:
            continue
        folds, units, preds = run_folds(quarters, horizon, specs, tag, save_predictions=save, threshold_rules=rules)
        if save:
            pd.concat(preds).to_parquet(OUT / f"predictions_{horizon}.parquet", index=False)
        for label, qs in ([("2025", rolling.TEST_QUARTERS), ("2026H1", rolling.RECENT_QUARTERS)] if tag == "test"
                          else [("2022-2023", rolling.BACKTEST_QUARTERS)]):
            sub = {k: v[v.period.isin(qs)] for k, v in units.items()}
            pooled(sub, horizon, ref).assign(period=label).to_csv(OUT / f"{tag}_{horizon}_pooled_{label}.csv", index=False)


def legacy(args):
    """Old single split (fit 2021-2023 sample, early stop on 2024Q1-like window, test 2025) with the
    baselines' original metrics, for continuity with the previous report."""
    horizon = args.horizon
    final = json.loads((OUT / f"final_{horizon}.json").read_text())
    spec = final["spec"]
    years = spec.get("train_years", 3.0)
    start = pd.Timestamp("2023-10-01") - pd.Timedelta(days=round(365.25 * years))
    fit = rolling.load_frame(horizon, start, "2023-10-01", sample=min(1.0, 2_100_000 / (6_400_000 * years)))
    calibration = rolling.load_frame(horizon, "2023-10-01", "2024-01-01")
    model = fit_model(spec, fit, calibration, horizon)
    rows = []
    for q in rolling.TEST_QUARTERS:
        f = rolling.Fold(q, horizon)
        df = rolling.load_frame(horizon, f.test_start, f.test_end)
        df["ml"] = predict(spec, model, df, horizon)
        rows.append(df[["flight_id", "flight_date", "origin", "destination", "departure_hour", "scheduled_departure_hhmm",
                        "disrupted", "ml"]])
    df = pd.concat(rows, ignore_index=True)
    if horizon == "booking":
        sets = choice_sets(df, by_period=True)
        res = choice_top1(sets, sets.ml, [(departure_minutes(sets).values, True)])[0]
    else:
        res = daily_precision_at(df, df.ml, 0.05)[0]
    res["fit_rows"] = len(fit)
    (OUT / f"legacy_{horizon}.json").write_text(json.dumps(res, indent=2))
    print(res)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["tune", "select", "test", "legacy"])
    parser.add_argument("--horizon", choices=["booking", "travel_day"], required=True)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--skip-backtest", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"tune": tune, "select": select, "test": test, "legacy": legacy}[args.stage](args)


if __name__ == "__main__":
    main()
