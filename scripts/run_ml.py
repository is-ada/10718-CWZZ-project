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
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flight_delay import rolling  # noqa: E402
from flight_delay.baselines import (LogisticBaseline, departure_minutes, expected_minutes,  # noqa: E402
                                    historical_frequency, historical_mean_delay, weather_checklist_score)
from flight_delay.evaluation import (NO_ARRIVAL_MINUTES, brier_scores, choice_sets, choice_top1,  # noqa: E402
                                     daily_precision_at, day_bootstrap, recall_at_fpr, threshold_for_fpr,
                                     warnings_at_threshold)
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
    "booking": ["A1 published on-time %", "A2 major-disruption frequency", "A3 earliest departure", "C logistic regression (baseline)",
                "A5 historical average delay", "Cm logistic regression, expected minutes (baseline)"],
    "travel_day": ["A4 weather checklist, history ties", "A4b weather checklist, hash ties", "A1 published on-time %",
                   "A2 major-disruption frequency", "C logistic regression (baseline)"],
}


def baseline_scores(df, horizon, lr=None, class_minutes=None, diverted=0.0):
    """name -> (risk score: higher = riskier, probabilities or None). Ties folded into the score.

    With ``class_minutes`` (booking, revised design) two minutes-based baselines are added: the
    historical average arrival delay and the logistic baseline's expected effective minutes."""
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
        if horizon == "booking" and class_minutes is not None:
            em = expected_minutes(probs, class_minutes, NO_ARRIVAL_MINUTES, diverted).to_numpy()
            out["Cm logistic regression, expected minutes (baseline)"] = (em + 1e-9 * dep, None)
    if horizon == "booking" and class_minutes is not None:
        out["A5 historical average delay"] = (historical_mean_delay(df).to_numpy() + 1e-9 * dep, None)
    return out


def class_mean_lateness(fit):
    """Mean effective minutes late (capped like evaluation.effective_minutes) per delay class
    (0: <15, 1: 15-59, 2: >=60) among completed fit-window flights."""
    eligible = fit.delay_label_eligible.astype(bool) & fit.delay_class.notna()
    late = fit.lateness.clip(upper=NO_ARRIVAL_MINUTES)
    return late[eligible].groupby(fit.delay_class[eligible]).mean().reindex([0, 1, 2]).to_numpy()


def divert_rate(fit):
    return float(fit.is_diverted.astype(float).mean())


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
    kind = spec.get("target", "binary")
    known, y = target(fit, kind)
    X = model_matrix(fit.loc[known], horizon, history_only=spec.get("history_only", False))
    kc, yc = target(calibration, kind)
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
                     threshold_rules=False, info=None):
    """Fit everything for one fold; return (test frame, calibration dict, methods, models).

    ``info`` (a dict, optional) receives per-method fit diagnostics: trees, seconds, fit rows.
    Folds built with ``floor=True`` (revised design) size the hashed sample from actual monthly
    flight counts; minutes-target models (``spec["target"] == "minutes"``) carry no probabilities."""
    horizon = fold.horizon
    max_rows = max([fit_rows, fit_rows_lr] + [s.get("fit_rows", 0) for s in specs.values()])
    fraction = (rolling.exact_sample_fraction(fold, max_rows * 1.05) if fold.floor
                else rolling.sample_fraction(fold, max_rows * 1.05))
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
        class_minutes = class_mean_lateness(fit) if (fold.floor and horizon == "booking") else None
        diverted = divert_rate(fit)
        for name, (s, p) in baseline_scores(test, horizon, lr, class_minutes, diverted).items():
            methods[name] = (s, p)
        for rule, w in windows.items():
            for name, (s, _) in baseline_scores(w, horizon, lr, class_minutes, diverted).items():
                cals[rule][name] = s
    for name, spec in specs.items():
        t = time.time()
        model = fit_model(spec, fit, calibration, horizon)
        p = predict(spec, model, test, horizon)
        assert p.ndim == 1, f"{name}: score must be one number per flight"
        probs = p if spec.get("target", "binary") == "binary" else None  # minutes are not probabilities
        methods[name] = (p + 1e-9 * departure_minutes(test).to_numpy() if horizon == "booking" else p, probs)
        for rule, w in windows.items():
            cals[rule][name] = predict(spec, model, w, horizon)
        log(f"  {name}: {time.time() - t:.0f}s" + (f", trees {model.best_iteration}" if hasattr(model, "best_iteration") else ""))
        if info is not None:
            info[name] = {"trees": getattr(model, "best_iteration", None), "seconds": round(time.time() - t),
                          "fit_rows": int(min(len(fit), spec.get("fit_rows") or len(fit)))}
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


BOOKING_UNIT_COLUMNS = ["disrupted", "binary_regret", "minutes_regret", "minutes_regret_L180"]


def pooled(units, horizon, reference):
    """Pooled decision metric with day-bootstrap intervals (and the paired difference vs reference).

    Booking: disruption rate of the picked flights. Travel day: recall at the pre-set threshold
    (task metric) and recall at a 5% false-alarm rate set within each quarter (model metric)."""
    first = next(iter(units.values()))
    columns = ([c for c in BOOKING_UNIT_COLUMNS if c in first.columns] if horizon == "booking"
               else [c for c in first.columns if c.startswith("warned")])
    rows = {name: {"method": name, "units": len(u)} for name, u in units.items()}
    for col in columns:
        tag = "" if col in ("disrupted", "warned") else col.removeprefix("warned_") + "_"
        if col == "warned_in_period":
            tag = "in_period_"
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


# --- revised design: triage-style temporal cross-validation ---------------------------------------
# screen  : stage 1, every configuration trained deployment-style on each screening quarter
#           (rolling.SCREEN_QUARTERS, before every test year) and scored on that quarter.
# matrix  : every shortlisted candidate and every baseline retrained for EVERY quarter
#           2019Q1-2026Q2 (rolling.MATRIX_QUARTERS); one CSV + one units parquet per quarter.
# audition: for every test quarter 2022Q1-2026Q2, choose the configuration on the non-COVID quarters
#           already published when that quarter's model is built (labeled_by), then score that
#           quarter; test quarters are pooled by year (2022 supplementary, 2023, 2024, 2025, 2026H1).
#           A quarter's choice never sees that quarter or anything not yet published.

OUT2 = ROOT / "results/ml_v2"
REVISED_OBJECTIVE = {"booking": ("minutes_regret", True), "travel_day": ("recall_at_fpr5_in_period", False)}
CURRENT_PRACTICE = {"booking": "A1 published on-time %", "travel_day": "A4 weather checklist, history ties"}
SCREEN_ROWS = 2_000_000
THRESHOLD_PREFIX = {"recent": "", "last_year_quarter": "last_year_quarter_", "last_year": "last_year_"}


def regression_configs(n=8, seed=719):
    """LightGBM regression on effective minutes: a Tweedie random search over the binary trials' space
    plus the variance power, and two untuned references (Tweedie and squared error)."""
    rng = np.random.default_rng(seed)
    specs = {}
    for i, spec in enumerate(search_space(rng, n)):
        spec["params"].update(objective="tweedie", metric="tweedie", tweedie_variance_power=float(rng.uniform(1.1, 1.9)))
        specs[f"lightgbm tweedie trial {i:02d}"] = {**spec, "target": "minutes"}
    specs["lightgbm tweedie default params"] = {
        "family": "lightgbm", "train_years": 3.0, "target": "minutes",
        "params": {"objective": "tweedie", "metric": "tweedie", "tweedie_variance_power": 1.5}}
    specs["lightgbm L2 regression default params"] = {
        "family": "lightgbm", "train_years": 3.0, "target": "minutes", "params": {"objective": "regression", "metric": "l2"}}
    return specs


DETERMINISTIC = {"deterministic": True, "force_col_wise": True}  # same trees for any thread count


def all_configs(trials=20):
    specs = {f"lightgbm trial {i:02d}": s for i, s in enumerate(search_space(np.random.default_rng(718), trials))}
    specs.update(other_families())
    specs.update(regression_configs())
    for spec in specs.values():
        if spec["family"] == "lightgbm":
            spec["params"] = {**spec.get("params", {}), **DETERMINISTIC}
    return specs


def write_atomic(frame, path):
    tmp = path.with_name(path.name + ".tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(tmp, index=False)
    else:
        frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def labeled_by(horizon, test_quarter):
    """Validation quarters for ``test_quarter``: non-COVID quarters fully labeled when that quarter's
    model is built (90-day travel-day / 120-day booking publication lag), i.e. ending by its labels_end."""
    cutoff = rolling.Fold(test_quarter, horizon).labels_end
    return [q for q in rolling.SELECTABLE_QUARTERS if (pd.Period(q, "Q") + 1).start_time <= cutoff]


def screen(args):
    """Stage 1 (revised): each configuration is trained as it would be deployed for each screening
    quarter and scored on all of that quarter's flights with the revised model metric."""
    horizon = args.horizon
    specs = all_configs(args.trials)
    folder = OUT2 / "screening"
    folder.mkdir(parents=True, exist_ok=True)
    for q in (args.quarters.split(",") if args.quarters else rolling.SCREEN_QUARTERS):
        out = folder / f"{horizon}_{q}.csv"  # one file per quarter: quarters can run as parallel processes
        rows = pd.read_csv(out).to_dict("records") if out.exists() else []
        done = {(r["period"], r["method"]) for r in rows}

        def save(r, q, extra=None, rows=rows, done=done, out=out):
            for row in r:
                row.update(extra or {})
                rows.append(row)
                done.add((q, row["method"]))
            write_atomic(pd.DataFrame(rows), out)

        todo = {k: v for k, v in specs.items() if (q, k) not in done}
        need_baselines = not all((q, b) in done for b in BASELINES[horizon])
        if not todo and not need_baselines:
            continue
        f0 = rolling.Fold(q, horizon, floor=True)
        test = rolling.load_frame(horizon, f0.test_start, f0.test_end)
        dep = departure_minutes(test).to_numpy()
        for years in sorted({s.get("train_years", 3.0) for s in todo.values()} | ({3.0} if need_baselines else set())):
            fold = rolling.Fold(q, horizon, train_years=years, floor=True)
            fraction = rolling.exact_sample_fraction(fold, SCREEN_ROWS * 1.05)
            fit = rolling.load_frame(horizon, fold.fit_start, fold.calibration_start, sample=fraction)
            calibration = rolling.load_frame(horizon, fold.calibration_start, fold.labels_end)
            log(f"screen {q} {horizon} years={years}: fit {len(fit):,} calibration {len(calibration):,} test {len(test):,}")
            meta = {"train_years": years, "effective_years": round(fold.effective_years, 3)}
            if years == 3.0 and need_baselines:
                lr = fit_lr_baseline(fit.iloc[:1_000_000], horizon)
                base = baseline_scores(test, horizon, lr, class_mean_lateness(fit), divert_rate(fit))
                r, _ = score(test, {"frame": test, **{k: v[0] for k, v in base.items()}}, horizon, base, q)
                save(r, q, meta)
                need_baselines = False
            for name, spec in todo.items():
                if spec.get("train_years", 3.0) != years:
                    continue
                t = time.time()
                model = fit_model(spec, fit, calibration, horizon)
                p = predict(spec, model, test, horizon)
                probs = p if spec.get("target", "binary") == "binary" else None
                sc = p + 1e-9 * dep if horizon == "booking" else p
                r, _ = score(test, {"frame": test, name: sc}, horizon, {name: (sc, probs)}, q)
                save(r, q, {**meta, "spec": json.dumps(spec), "trees": getattr(model, "best_iteration", None),
                            "seconds": round(time.time() - t)})
                key = REVISED_OBJECTIVE[horizon][0]
                log(f"  {name}: {r[0][key]:.4f} ({time.time() - t:.0f}s)")
            del fit, calibration


def revised_candidates(args):
    """Shortlist from the screening quarters (mean of the revised model metric over them): the three
    best binary LightGBM trials, LightGBM defaults, the two best Tweedie (minutes) configurations,
    the best logistic regression, random forest and MLP, and the previous submission's final model."""
    horizon = args.horizon
    t = pd.concat([pd.read_csv(OUT2 / "screening" / f"{horizon}_{q}.csv") for q in rolling.SCREEN_QUARTERS],
                  ignore_index=True)
    t.to_csv(OUT2 / f"screening_{horizon}.csv", index=False)
    for q in rolling.SCREEN_QUARTERS:
        missing = set(BASELINES[horizon]) - set(t[t.period == q].method)
        assert not missing, f"baselines not screened in {q}: {missing}"
    t = t[t.spec.notna()]
    missing = set(all_configs(args.trials)) - set(t.method)
    assert not missing, f"configurations never screened: {sorted(missing)}"
    key, lower = REVISED_OBJECTIVE[horizon]
    counts = t.groupby("method").period.nunique()
    assert counts.eq(len(rolling.SCREEN_QUARTERS)).all(), counts[counts.ne(len(rolling.SCREEN_QUARTERS))]
    rank = t.groupby("method")[key].mean().sort_values(ascending=lower)
    names = list(rank.index)
    pick = lambda prefix, k: [n for n in names if n.startswith(prefix)][:k]
    chosen = pick("lightgbm trial", 3) + ["lightgbm default params"] + pick("lightgbm tweedie", 2)
    for family in ["logistic", "random forest", "mlp"]:
        chosen += pick(family, 1)
    # The previous submission's final model was chosen on 2024 outcomes. It is retrained in every
    # quarter as a fixed reference, but no rule may select it unless screening shortlisted it.
    previous = json.loads((OUT / f"final_{horizon}.json").read_text())["name"]
    reference = None
    if previous not in chosen:
        chosen.append(previous)
        reference = previous
    specs = {n: json.loads(t[t.method == n].spec.iloc[0]) for n in chosen}
    (OUT2 / f"candidates_{horizon}.json").write_text(json.dumps(
        {"objective": key, "screen_quarters": rolling.SCREEN_QUARTERS, "previous_final": previous,
         "reference_only": reference, "screen_mean": {n: float(rank[n]) for n in names}, "candidates": specs}, indent=2))
    log(f"candidates: {chosen}")


def matrix_quarter(q, horizon, specs):
    rows, units, ids = [], [], None
    for years in sorted({s.get("train_years", 3.0) for s in specs.values()} | {3.0}):
        group = {k: s for k, s in specs.items() if s.get("train_years", 3.0) == years}
        fold = rolling.Fold(q, horizon, train_years=years, floor=True)
        info = {}
        test, cal, methods, _ = methods_for_fold(fold, group, with_baselines=(years == 3.0),
                                                 threshold_rules=(horizon == "travel_day"), info=info)
        if ids is None:
            ids = test.flight_id.to_numpy()
        assert len(test) == len(ids) and (test.flight_id.to_numpy() == ids).all(), "test rows differ between groups"
        r, u = score(test, cal, horizon, methods, q)
        for row in r:
            row.update(train_years=years, effective_years=round(fold.effective_years, 3),
                       fit_start=str(fold.fit_start.date()), **info.get(row["method"], {}))
        rows += r
        for name, frame in u.items():
            keep = [c for c in BOOKING_UNIT_COLUMNS if c in frame] if horizon == "booking" else \
                [c for c in frame.columns if c.startswith("warned")]
            units.append(frame[["flight_date"] + keep].assign(method=name))
        del test, cal, methods
    U = pd.concat(units, ignore_index=True)
    for c in U.columns:
        if U[c].dtype == "float64":
            U[c] = U[c].astype("float32")
    U["method"] = U.method.astype("category")
    return pd.DataFrame(rows), U


def matrix(args):
    """Retrain every candidate and baseline for every quarter (resumable; run several workers at
    once: each claims the next unfinished quarter through a lock file)."""
    horizon = args.horizon
    specs = json.loads((OUT2 / f"candidates_{horizon}.json").read_text())["candidates"]
    folder = OUT2 / "matrix" / horizon
    folder.mkdir(parents=True, exist_ok=True)
    order = args.quarters.split(",") if args.quarters else \
        [q for q in rolling.MATRIX_QUARTERS if q not in rolling.COVID_QUARTERS] + rolling.COVID_QUARTERS
    import fcntl
    import traceback
    for q in order:
        done = folder / f"{q}.csv"
        if done.exists():
            continue
        fd = os.open(folder / f"{q}.lock", os.O_CREAT | os.O_WRONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # released by the kernel if this process dies
        except BlockingIOError:
            os.close(fd)
            continue
        try:
            if done.exists():
                continue
            t = time.time()
            rows, units = matrix_quarter(q, horizon, specs)
            write_atomic(units, folder / f"{q}_units.parquet")
            write_atomic(rows, done)  # written last: marks the quarter complete
            log(f"matrix {horizon} {q} done in {time.time() - t:.0f}s")
        except Exception:
            log(f"matrix {horizon} {q} FAILED\n{traceback.format_exc()}")
        finally:
            os.close(fd)
    missing = [q for q in order if not (folder / f"{q}.csv").exists()]
    if missing:
        log(f"matrix {horizon}: quarters not finished (failed or still running elsewhere): {missing}")


def select_by_rule(rule, loss, frame_start):
    """Pick the row (model group) of ``loss`` (groups x quarters, lower is better) by an audition rule."""
    if rule == "mean":  # PRIMARY: equal-weight mean over every selection quarter
        score_ = loss.mean(axis=1)
    elif rule == "last_year":  # only the four most recent selection quarters
        score_ = loss[loss.columns[-4:]].mean(axis=1)
    elif rule == "recency":  # exponential decay, half-life one year
        age = np.array([(pd.Period(frame_start, "Q") - pd.Period(q, "Q")).n for q in loss.columns], dtype=float)
        w = 0.5 ** (age / 4)
        score_ = (loss * w).sum(axis=1) / w.sum()
    elif rule == "worst":  # smallest worst-quarter regret against the best group of that quarter
        score_ = (loss - loss.min(axis=0)).max(axis=1)
    else:
        raise ValueError(rule)
    return score_.sort_index().idxmin()


SELECTION_RULES = ["mean", "last_year", "recency", "worst"]


def quarter_picks(loss, pool, test_quarters, horizon, rule="mean"):
    """One choice per test quarter: the member of ``pool`` with the best ``rule`` score over the
    non-COVID quarters already published when that quarter's model is built (``labeled_by``)."""
    return {q: select_by_rule(rule, loss.loc[pool, labeled_by(horizon, q)], q) for q in test_quarters}


def pick_units(folder, picks_by_role, quarters):
    """role -> unit rows pooled over ``quarters``, each quarter contributing that role's pick for it."""
    out = {role: [] for role in picks_by_role}
    for q in quarters:
        u = pd.read_parquet(folder / f"{q}_units.parquet")
        method = u.method.astype(str)
        for role, picks in picks_by_role.items():
            part = u[method == picks[q]]
            assert len(part), f"{q}: no units for {picks[q]}"
            out[role].append(part.drop(columns="method"))
    return {role: pd.concat(parts, ignore_index=True) for role, parts in out.items()}


def describe_picks(picks):
    """(distinct picks in order, joined by ' / '; 'quarter=pick' list)."""
    return " / ".join(dict.fromkeys(picks.values())), ";".join(f"{q}={p}" for q, p in picks.items())


def audition(args):
    horizon = args.horizon
    folder = OUT2 / "matrix" / horizon
    cand = json.loads((OUT2 / f"candidates_{horizon}.json").read_text())
    ml = [n for n in cand["candidates"] if n != cand.get("reference_only")]
    rows = pd.concat([pd.read_csv(f) for f in sorted(folder.glob("*.csv"))], ignore_index=True)
    rows.to_csv(OUT2 / f"matrix_{horizon}.csv", index=False)
    key, lower = REVISED_OBJECTIVE[horizon]
    M = rows.pivot_table(index="method", columns="period", values=key, aggfunc="first")
    M = M[sorted(M.columns)]
    M.to_csv(OUT2 / f"matrix_{horizon}_{key}_wide.csv")
    loss = M if lower else -M
    have = set(M.columns)
    base = [b for b in BASELINES[horizon] if b in M.index]
    practice = CURRENT_PRACTICE[horizon]

    final_path = OUT2 / f"final_{horizon}.json"
    final_path.unlink(missing_ok=True)
    rule_rows, frame_rows = [], []
    for frame, test_q in list(rolling.FRAMES.items()) + [("deploy", [])]:
        # One choice per test quarter, on the quarters published when that quarter's model is built.
        # deploy: the choice made today for the next quarter (all labels through 2026Q2 are published).
        sels = {q: labeled_by(horizon, q) for q in test_q}
        sel_all = sorted(set().union(*sels.values())) if test_q else list(rolling.SELECTABLE_QUARTERS)
        missing = sorted(set(sel_all + test_q) - have)
        if missing:
            log(f"frame {frame}: missing quarters {missing}; skipped")
            continue
        gaps = M.loc[ml + base, sel_all + test_q].isna()
        assert not gaps.any().any(), f"frame {frame}: missing cells {gaps.stack()[gaps.stack()].index.tolist()[:10]}"
        if not test_q:
            start = str(pd.Period(sel_all[-1], "Q") + 1)
            for rule in SELECTION_RULES:
                rule_rows.append({"frame": frame, "rule": rule, "selection_quarters": f"{sel_all[0]}..{sel_all[-1]} ({len(sel_all)})",
                                  "selection_list": ",".join(sel_all), "chosen": select_by_rule(rule, loss.loc[ml, sel_all], start)})
            chosen = select_by_rule("mean", loss.loc[ml, sel_all], start)
            best_base = select_by_rule("mean", loss.loc[base, sel_all], start)
            threshold_rule = choose_threshold_rule(rows[rows.period.isin(sel_all)], chosen)[0] if horizon == "travel_day" else None
            final_path.write_text(json.dumps(
                {"name": chosen, "spec": cand["candidates"][chosen], "rule": "mean over selectable quarters",
                 "selection_quarters": sel_all, "best_baseline": best_base, "threshold_rule": threshold_rule}, indent=2))
            continue
        for rule in SELECTION_RULES:
            picks = quarter_picks(loss, ml, test_q, horizon, rule)
            chosen, by_quarter = describe_picks(picks)
            rule_rows.append({
                "frame": frame, "rule": rule,
                "selection_quarters": f"{len(sels[test_q[0]])}-{len(sels[test_q[-1]])} (through {sels[test_q[-1]][-1]})",
                "selection_list": ",".join(sels[test_q[0]]), "chosen": chosen, "chosen_by_quarter": by_quarter,
                "best_in_hindsight": describe_picks({q: loss.loc[ml, q].idxmin() for q in test_q})[0],
                "audition_regret": float(np.mean([loss.loc[picks[q], q] - loss.loc[ml, q].min() for q in test_q])),
                "chosen_test_metric": float(np.mean([M.loc[picks[q], q] for q in test_q]))})
        roles = {"ML (selected)": quarter_picks(loss, ml, test_q, horizon),
                 "best baseline (selected)": quarter_picks(loss, base, test_q, horizon),
                 "current practice": {q: practice for q in test_q}}
        threshold_rule = None
        if horizon == "travel_day":  # superseded 5% warning: threshold rule fixed at the year's first quarter
            threshold_rule, _ = choose_threshold_rule(rows[rows.period.isin(sels[test_q[0]])], roles["ML (selected)"][test_q[0]])
        units = pick_units(folder, roles, test_q)
        for ref_role in ["best baseline (selected)", "current practice"]:
            pooled_ = pooled(units, horizon, ref_role).set_index("method")
            for role, picks in roles.items():
                if ref_role == "current practice" and role != "ML (selected)":
                    continue
                name, by_quarter = describe_picks(picks)
                rec = {"frame": frame, "role": role, "method": name, "picks": by_quarter, "reference": ref_role,
                       "selection_quarters": len(sels[test_q[0]]), "selection_quarters_last": len(sels[test_q[-1]]),
                       "test_quarters": ",".join(test_q),
                       "model_metric_test_mean": float(np.mean([M.loc[picks[q], q] for q in test_q])),
                       **pooled_.loc[role].to_dict()}
                if horizon == "travel_day":
                    far = pd.concat([rows[(rows.method == picks[q]) & (rows.period == q)] for q in test_q])
                    col = ("" if threshold_rule == "recent" else threshold_rule + "::") + "false_alarm_rate"
                    rec.update(threshold_rule=threshold_rule, far_min=float(far[col].min()), far_max=float(far[col].max()),
                               far_mean=float(far[col].mean()),
                               task_value=rec.get(THRESHOLD_PREFIX[threshold_rule] + "value"))
                frame_rows.append(rec)
        log(f"frame {frame}: selected {describe_picks(roles['ML (selected)'])[1]}; "
            f"best baseline {describe_picks(roles['best baseline (selected)'])[0]}")
    pd.DataFrame(rule_rows).to_csv(OUT2 / f"audition_rules_{horizon}.csv", index=False)
    pd.DataFrame(frame_rows).to_csv(OUT2 / f"frames_{horizon}.csv", index=False)


def _picks(sets, score, dep):
    """choice_set -> row label of its recommended flight (lowest score, then earliest departure, then id),
    the same order as evaluation.choice_top1."""
    order = pd.DataFrame({"set": sets.choice_set.values, "s": np.asarray(score, float), "dep": dep,
                          "fid": sets.flight_id.values}, index=sets.index)
    first = order.sort_values(["set", "s", "dep", "fid"], kind="mergesort").drop_duplicates("set")
    return pd.Series(first.index, index=first.set.values)


def compliance(args):
    """Offline proxies for travelers who do not take the recommendation (price, airline), for the
    booking model selected for each held-out quarter: how often its pick differs from what a traveler
    would book by on-time % or earliest departure (and switches airline or departs later), and the
    regret when the choice is restricted to one airline or to the default rule's top two options."""
    h = "booking"
    cand = json.loads((OUT2 / f"candidates_{h}.json").read_text())["candidates"]
    frames = pd.read_csv(OUT2 / f"frames_{h}.csv", dtype={"frame": str})
    picks = frames[frames.role.eq("ML (selected)") & frames.reference.eq("best baseline (selected)")].picks
    chosen = dict(kv.split("=", 1) for cell in picks for kv in cell.split(";"))  # test quarter -> its pick
    rows = []
    for q in rolling.FRAMES["2025"] + rolling.FRAMES["2026H1"]:
        name, spec = chosen[q], cand[chosen[q]]
        fold = rolling.Fold(q, h, train_years=spec.get("train_years", 3.0), floor=True)
        test, _, methods, _ = methods_for_fold(fold, {name: spec}, with_baselines=True)
        sets = choice_sets(test, by_period=True)
        dep = departure_minutes(sets).to_numpy()
        at = test.index.get_indexer(sets.index)
        compare = {"ML": name, "A1": "A1 published on-time %", "A3": "A3 earliest departure"}
        picks = {k: _picks(sets, methods[m][0][at], dep) for k, m in compare.items()}
        dep_s = pd.Series(dep, index=sets.index)
        row = {"quarter": q, "sets": int(sets.choice_set.nunique()), "multi_airline_sets": float(
            sets.groupby("choice_set").carrier.nunique().gt(1).mean())}
        ml = picks["ML"]
        for k in ["A1", "A3"]:
            other = picks[k].loc[ml.index]
            row[f"differs_from_{k}"] = float((sets.loc[ml.values, "flight_id"].values
                                              != sets.loc[other.values, "flight_id"].values).mean())
            row[f"switches_airline_vs_{k}"] = float((sets.loc[ml.values, "carrier"].astype(str).values
                                                     != sets.loc[other.values, "carrier"].astype(str).values).mean())
            row[f"later_departure_vs_{k}"] = float((dep_s.loc[ml.values].values > dep_s.loc[other.values].values).mean())
        # airline-loyal traveler: choose only among one carrier's options (sub-sets with >= 2 options)
        loyal = sets.assign(choice_set=sets.groupby(["choice_set", "carrier"], observed=True).ngroup())
        loyal = loyal[loyal.groupby("choice_set").flight_id.transform("size").ge(2)]
        la = test.index.get_indexer(loyal.index)
        ldep = departure_minutes(loyal).to_numpy()
        for k, m in compare.items():
            summ, _ = choice_top1(loyal, pd.Series(methods[m][0][la], index=loyal.index), [(ldep, True)])
            row[f"same_airline_minutes_regret_{k}"] = summ["minutes_regret"]
            row[f"same_airline_binary_regret_{k}"] = summ["binary_regret"]
        row["same_airline_sets"] = summ["choice_sets"]
        row["same_airline_random_minutes_regret"] = summ["uninformed_minutes_regret"]
        # model as a tie-breaker among the on-time-% top two
        a1 = methods[compare["A1"]][0][at]
        rank = pd.Series(a1, index=sets.index).groupby(sets.choice_set.values).rank(method="first")
        top2 = sets[rank.le(2).values]
        ta = test.index.get_indexer(top2.index)
        tdep = departure_minutes(top2).to_numpy()
        for k, m in compare.items():
            summ, _ = choice_top1(top2, pd.Series(methods[m][0][ta], index=top2.index), [(tdep, True)], minutes=True)
            row[f"top2_picked_minutes_{k}"] = summ["picked_minutes"]
        for k, m in compare.items():
            summ, _ = choice_top1(sets, pd.Series(methods[m][0][at], index=sets.index), [(dep, True)])
            row[f"full_minutes_regret_{k}"] = summ["minutes_regret"]
        row["full_random_minutes_regret"] = summ["uninformed_minutes_regret"]
        full_best = summ["picked_minutes"] - summ["minutes_regret"]  # mean minutes of each set's best option
        for k in compare:  # tie-breaker regret measured against the best option of the FULL set
            row[f"top2_minutes_regret_{k}"] = row.pop(f"top2_picked_minutes_{k}") - full_best
        rows.append(row)
        log(f"compliance {q}: " + ", ".join(f"{k}={v:.3f}" for k, v in row.items() if isinstance(v, float)))
        pd.DataFrame(rows).to_csv(OUT2 / "compliance_booking.csv", index=False)

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["tune", "select", "test", "legacy", "screen", "candidates", "matrix", "audition",
                                          "compliance"])
    parser.add_argument("--horizon", choices=["booking", "travel_day"], required=True)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--skip-backtest", action="store_true")
    parser.add_argument("--quarters", help="matrix: comma-separated quarters (default: all, COVID quarters last)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    OUT2.mkdir(parents=True, exist_ok=True)
    {"tune": tune, "select": select, "test": test, "legacy": legacy, "screen": screen, "candidates": revised_candidates,
     "matrix": matrix, "audition": audition, "compliance": compliance}[args.stage](args)


if __name__ == "__main__":
    main()
