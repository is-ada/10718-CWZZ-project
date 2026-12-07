"""Travel-day evaluation in minutes: how far the 2-hour-before-departure delay estimate is off.

Replaces the warning-at-5%-false-alarms metric. Two hours before departure the system tells the
ticket holder how late the flight is expected to arrive. The task and model metric is the mean
absolute error of that estimate in minutes per flight (effective minutes: arrival lateness, early = 0,
capped; cancelled or diverted = NO_ARRIVAL_MINUTES), selected and tested with ``audition --metric mae``;
RMSE is kept as a sensitivity check (``--metric rmse``). Current practice is the schedule (assume on time).

    python scripts/run_travel_minutes.py screen --quarters 2021Q3     # stage 1 (one process per quarter)
    python scripts/run_travel_minutes.py candidates
    python scripts/run_travel_minutes.py matrix                       # several workers in parallel
    python scripts/run_travel_minutes.py audition

Same temporal design as scripts/run_ml.py (screen / matrix / audition): every shortlisted model and
baseline retrained deployment-style for each quarter 2019Q1-2026Q2; for each test quarter the model is
chosen only on non-COVID quarters published when that quarter's model is built (run_ml.labeled_by).
Outputs: results/ml_v2/travel_minutes/.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_spec = importlib.util.spec_from_file_location("run_ml", ROOT / "scripts" / "run_ml.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

from flight_delay import rolling  # noqa: E402
from flight_delay.baselines import LogisticBaseline, expected_minutes, historical_mean_delay, lr_features  # noqa: E402
from flight_delay.evaluation import NO_ARRIVAL_MINUTES, effective_minutes  # noqa: E402
from flight_delay.models import CATEGORICAL, model_matrix, numeric_columns, target  # noqa: E402

H = "travel_day"
OUT = R.OUT2 / "travel_minutes"
FIT_ROWS = 2_000_000
BASELINES = ["S schedule (assume on time)", "K constant (training mean)", "A5 historical average delay",
             "Cm logistic regression, expected minutes", "C1 linear median regression (baseline)"]
CURRENT_PRACTICE = "S schedule (assume on time)"
OBJECTIVE = "rmse_minutes"  # shortlist key of the first pass (mean estimators)
METRIC_COLUMN = {"mae": "mae_minutes", "rmse": "rmse_minutes"}  # audition --metric
log = R.log


class LinearMinutes:
    """Linear regression on effective minutes: squared loss (ridge; conditional mean) or absolute
    loss (averaged SGD; conditional median).

    ``features="all"`` uses the full model matrix (median-imputed with indicators, clipped to the
    training 0.1-99.9 percentiles, standardized; categories one-hot); ``features="baseline"`` uses the
    logistic baseline's handful of interpretable features."""

    def __init__(self, features="all", loss="l2", alpha=1e-5, max_iter=15):
        self.features, self.loss, self.alpha, self.max_iter = features, loss, alpha, max_iter

    def _matrix(self, df):
        return lr_features(df, weather=True) if self.features == "baseline" else model_matrix(df, H)

    def fit(self, df, y):
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import SGDRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        X = self._matrix(df)
        self.num = numeric_columns(X) if self.features == "all" else list(X.columns)
        self.low, self.high = X[self.num].quantile(0.001), X[self.num].quantile(0.999)
        parts = [("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), self.num)]
        if self.features == "all":
            parts.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=1000), CATEGORICAL))
        if self.loss == "l1":
            reg = SGDRegressor(loss="epsilon_insensitive", epsilon=0.0, alpha=self.alpha, max_iter=self.max_iter,
                               tol=None, average=True, random_state=718)
        else:
            from sklearn.linear_model import Ridge
            reg = Ridge(alpha=1.0)
        self.pipeline = make_pipeline(ColumnTransformer(parts), reg)
        self.pipeline.fit(self._clip(X), y)
        return self

    def _clip(self, X):
        X = X.copy()
        X[self.num] = X[self.num].clip(self.low, self.high, axis=1)
        return X

    def predict_df(self, df):
        return np.clip(self.pipeline.predict(self._clip(self._matrix(df))), 0, None)


# Distribution model: multiclass LightGBM on binned effective minutes, reporting the median of the
# predicted distribution (the absolute-error optimum). Class 0 = exactly 0 (early or on time); class k
# = (DIST_EDGES[k-1], DIST_EDGES[k]] minutes; the last class (240, 420] includes no-arrival (420).
DIST_BINS = {"coarse": [0, 5, 15, 30, 60, 120, 240, 420],
             "fine": [0, 2, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 420]}
DIST_EDGES = DIST_BINS["coarse"]


def minutes_class(y, edges=None):
    edges = edges or DIST_EDGES
    y = np.asarray(y, dtype=float)
    return (np.searchsorted(np.array(edges[1:], float), y, side="left") + (y > 0)).astype(int)


def median_from_probs(P, edges=None):
    """Median of a binned distribution: the class where the CDF reaches 0.5, interpolated linearly
    within the class (class 0 is a point mass at 0)."""
    edges = edges or DIST_EDGES
    n, k = P.shape
    cdf = np.cumsum(P, axis=1)
    c = np.minimum((cdf < 0.5).sum(axis=1), k - 1)
    rows = np.arange(n)
    prev = np.where(c > 0, cdf[rows, np.maximum(c - 1, 0)], 0.0)
    frac = np.clip((0.5 - prev) / np.maximum(P[rows, c], 1e-12), 0, 1)
    lo = np.array([0.0] + edges[:-1], float)[c]
    hi = np.array([0.0] + edges[1:], float)[c]
    return np.where(c == 0, 0.0, lo + frac * (hi - lo))


def configs():
    """Stage-1 space. Mean estimators (the squared-error optimum): the same LightGBM Tweedie random
    search as in run_ml.regression_configs (8 trials + reference), LightGBM squared error, and ridge
    regression on all features. Median estimators (the absolute-error optimum), kept for contrast:
    LightGBM L1, LightGBM Huber, and linear median regression."""
    det = R.DETERMINISTIC
    specs = {k: {**v, "params": {**v["params"], **det}} for k, v in R.regression_configs().items()
             if k.startswith("lightgbm tweedie")}
    ref = lambda **p: {"family": "lightgbm", "train_years": 3.0, "target": "minutes", "params": {**p, **det}}
    specs["lightgbm L2 reference"] = ref(objective="regression", metric="l2")
    specs["lightgbm Huber reference"] = ref(objective="huber", alpha=30.0, metric="l1")
    specs["lightgbm L1 reference"] = ref(objective="regression_l1", metric="l1")
    specs["linear regression, all features"] = {"family": "linear", "target": "minutes", "fit_rows": 500_000,
                                                "params": {"features": "all", "loss": "l2"}}
    specs["linear median regression, all features"] = {"family": "linear", "target": "minutes", "fit_rows": 500_000,
                                                       "params": {"features": "all", "loss": "l1"}}
    # absolute-error (median) random search over the same space, for the MAE evaluation
    rng = np.random.default_rng(720)
    for i, spec in enumerate(R.search_space(rng, 8)):
        spec["params"].update(objective="regression_l1", metric="l1", **det)
        specs[f"lightgbm L1 trial {i:02d}"] = {**spec, "target": "minutes"}
    # distribution models (median of the predicted distribution)
    for i, (years, p) in enumerate([(5.0, {"learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 200}),
                                    (5.0, {"learning_rate": 0.05, "num_leaves": 255, "min_child_samples": 1000}),
                                    (3.0, {"learning_rate": 0.1, "num_leaves": 31, "min_child_samples": 200}),
                                    (3.0, {"learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 200})]):
        specs[f"lightgbm distribution {i:02d}"] = {"family": "lightgbm_dist", "train_years": years, "target": "minutes",
                                                   "params": {**p, **det}}
    # random search for the distribution model: tree settings, window, binning (8 or 14 classes) and the
    # early-stopping criterion (multi-class log loss, or the MAE of the predicted median itself)
    rng = np.random.default_rng(721)
    for i in range(12):
        p = {"learning_rate": float(np.exp(rng.uniform(np.log(0.04), np.log(0.2)))),
             "num_leaves": int(np.exp(rng.uniform(np.log(15), np.log(255)))),
             "min_child_samples": int(np.exp(rng.uniform(np.log(100), np.log(5000)))),
             "feature_fraction": float(rng.uniform(0.5, 1.0)), "bagging_fraction": float(rng.uniform(0.5, 1.0)),
             "lambda_l2": float(np.exp(rng.uniform(np.log(1e-3), np.log(30)))), "max_bin": 63, **det}
        specs[f"lightgbm distribution trial {i:02d}"] = {
            "family": "lightgbm_dist", "train_years": float(rng.choice([2.0, 3.0, 5.0])), "target": "minutes",
            "bins": str(rng.choice(["coarse", "fine"])), "early_stop": str(rng.choice(["logloss", "mae"])), "params": p}
    return specs


def fit_predict(spec, fit, calibration, test):
    t = time.time()
    if spec["family"] == "lightgbm_dist":
        p, trees = fit_distribution(spec, fit, calibration, test)
        return p, {"trees": trees, "seconds": round(time.time() - t)}
    if spec["family"] == "linear":
        rows = spec.get("fit_rows")
        f = fit.iloc[np.sort(np.random.default_rng(718).choice(len(fit), rows, replace=False))] if rows and len(fit) > rows else fit
        known, y = target(f, "minutes")
        model = LinearMinutes(**spec.get("params", {})).fit(f.loc[known], y)
        p = model.predict_df(test)
    else:
        model = R.fit_model(spec, fit, calibration, H)
        p = np.clip(R.predict(spec, model, test, H), 0, None)
    return p, {"trees": getattr(model, "best_iteration", None), "seconds": round(time.time() - t)}


def fit_distribution(spec, fit, calibration, test):
    """Multiclass LightGBM over minute bins; returns the median of the predicted distribution on test.
    Early stopping on the last 91 published days: multi-class log loss, or (``early_stop="mae"``) the
    MAE of the predicted median on a fixed 500k sample of that window."""
    import lightgbm as lgb
    from flight_delay.models import LGBM
    edges = DIST_BINS[spec.get("bins", "coarse")]
    kf, yf = target(fit, "minutes")
    kc, yc = target(calibration, "minutes")
    cal = calibration.loc[kc]
    by_mae = spec.get("early_stop", "logloss") == "mae"
    if by_mae and len(cal) > 500_000:
        idx = np.sort(np.random.default_rng(718).choice(len(cal), 500_000, replace=False))
        cal, yc = cal.iloc[idx], yc[idx]
    m = LGBM({**spec["params"], "objective": "multiclass", "num_class": len(edges),
              "metric": "None" if by_mae else "multi_logloss"})
    Xf = model_matrix(fit.loc[kf], H)
    m.categories = {c: sorted(Xf[c].unique()) for c in CATEGORICAL}
    train = lgb.Dataset(m._frame(Xf), minutes_class(yf, edges), categorical_feature=CATEGORICAL, free_raw_data=True)
    valid = lgb.Dataset(m._frame(model_matrix(cal, H)), minutes_class(yc, edges), reference=train)
    feval = None
    if by_mae:
        def feval(preds, _):
            return "mae_of_median", float(np.mean(np.abs(median_from_probs(preds, edges) - yc))), False
    booster = lgb.train(m.params, train, spec.get("n_estimators", 2000), valid_sets=[valid], feval=feval,
                        callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])
    best = booster.best_iteration or booster.current_iteration()
    P = booster.predict(m._frame(model_matrix(test, H)), num_iteration=best)
    return median_from_probs(P, edges), best


def baseline_predictions(fit, test):
    """Minutes estimates of the baselines (all fit on the fold's training window only)."""
    y_fit = effective_minutes(fit)
    out = {"S schedule (assume on time)": np.zeros(len(test)),
           # no-information reference: one number for every flight (corrects the schedule's bias only)
           "K constant (training mean)": np.full(len(test), float(y_fit.mean())),
           "A5 historical average delay": historical_mean_delay(test).clip(lower=0).to_numpy()}
    lr = R.fit_lr_baseline(fit.iloc[:1_000_000], H)
    out["Cm logistic regression, expected minutes"] = expected_minutes(
        lr.predict(test), R.class_mean_lateness(fit), NO_ARRIVAL_MINUTES, R.divert_rate(fit)).to_numpy()
    f = fit.iloc[:1_000_000]
    known, y = target(f, "minutes")
    out["C1 linear median regression (baseline)"] = LinearMinutes("baseline", "l1").fit(f.loc[known], y).predict_df(test)
    return out


def score(test, preds, period):
    """Per-method error of the minutes estimate; units are per-day sums for the day bootstrap."""
    y = effective_minutes(test).to_numpy(dtype=float)
    y180 = effective_minutes(test, 180).to_numpy(dtype=float)  # sensitivity: L = 180 (cap and cancellation)
    known = ~np.isnan(y)
    late = test.lateness.clip(upper=NO_ARRIVAL_MINUTES).to_numpy(dtype=float)
    completed = ~np.isnan(late)
    gone = (test.no_arrival.to_numpy(dtype=float) == 1)[known]
    days = test.flight_date.to_numpy()[known]
    rows, units = [], []
    for name, p in preds.items():
        p = np.asarray(p, dtype=float)
        assert p.shape == y.shape and np.isfinite(p).all(), name
        e = p[known] - y[known]
        a = np.abs(e)
        e180 = p[known] - y180[known]
        rows.append({"period": period, "method": name, "flights": int(known.sum()), "mae_minutes": float(a.mean()),
                     "rmse_minutes": float(np.sqrt(np.mean(e ** 2))), "bias_minutes": float(e.mean()),
                     "rmse_L180": float(np.sqrt(np.mean(e180 ** 2))),
                     "rmse_completed": float(np.sqrt(np.mean(e[~gone] ** 2))),
                     "no_arrival_share_of_sq_error": float(np.sum(e[gone] ** 2) / np.sum(e ** 2)),
                     "mean_estimate": float(p[known].mean()), "mean_actual": float(y[known].mean()),
                     "within_15": float((a <= 15).mean()),
                     "mae_completed": float(np.abs(p[completed] - late[completed]).mean())})
        u = pd.DataFrame({"flight_date": days, "abs": a, "sq": e ** 2, "sq180": e180 ** 2,
                          "sq_completed": np.where(gone, 0.0, e ** 2), "completed": (~gone).astype(float)})
        u = u.groupby("flight_date").agg(abs_sum=("abs", "sum"), sq_sum=("sq", "sum"), sq180_sum=("sq180", "sum"),
                                         sq_completed_sum=("sq_completed", "sum"), n_completed=("completed", "sum"),
                                         n=("abs", "size")).reset_index()
        units.append(u.assign(method=name))
    return rows, pd.concat(units, ignore_index=True)


METRICS = ["rmse", "mae", "rmse_L180", "rmse_completed"]


def day_bootstrap(units, reference, n=2000, seed=718):
    """Pooled RMSE and MAE per method with 95% intervals from resampling whole days (the same draws for
    every method), and paired differences against ``reference``."""
    days = pd.Index(sorted(set().union(*[set(u.flight_date) for u in units.values()])))
    w = np.random.default_rng(seed).multinomial(len(days), np.full(len(days), 1 / len(days)), size=n)
    out, draws = {}, {}
    for name, u in units.items():
        cols = ["abs_sum", "sq_sum", "sq180_sum", "sq_completed_sum", "n_completed", "n"]
        g = u.groupby("flight_date")[cols].sum().reindex(days, fill_value=0)
        cnt, cnt_c = w @ g.n.to_numpy(), w @ g.n_completed.to_numpy()
        draws[name] = {"rmse": np.sqrt((w @ g.sq_sum.to_numpy()) / cnt), "mae": (w @ g.abs_sum.to_numpy()) / cnt,
                       "rmse_L180": np.sqrt((w @ g.sq180_sum.to_numpy()) / cnt),
                       "rmse_completed": np.sqrt((w @ g.sq_completed_sum.to_numpy()) / cnt_c)}
        tot = g.sum()
        point = {"rmse": float(np.sqrt(tot.sq_sum / tot.n)), "mae": float(tot.abs_sum / tot.n),
                 "rmse_L180": float(np.sqrt(tot.sq180_sum / tot.n)),
                 "rmse_completed": float(np.sqrt(tot.sq_completed_sum / tot.n_completed))}
        out[name] = {}
        for m in METRICS:
            out[name].update({m: point[m], f"{m}_ci_low": float(np.quantile(draws[name][m], .025)),
                              f"{m}_ci_high": float(np.quantile(draws[name][m], .975))})
    for name in units:
        if name == reference:
            continue
        for m in METRICS:
            d = draws[name][m] - draws[reference][m]
            out[name].update({f"{m}_diff": out[name][m] - out[reference][m],
                              f"{m}_diff_ci_low": float(np.quantile(d, .025)),
                              f"{m}_diff_ci_high": float(np.quantile(d, .975))})
    return out


# --- stages -----------------------------------------------------------------------------------

def screen(args):
    specs = configs()
    folder = OUT / "screening"
    folder.mkdir(parents=True, exist_ok=True)
    if args.configs:
        wanted = set(args.configs.split(","))
        assert wanted <= set(specs), sorted(wanted - set(specs))
        specs = {k: v for k, v in specs.items() if k in wanted}
    for q in (args.quarters.split(",") if args.quarters else rolling.SCREEN_QUARTERS):
        out = folder / (f"{q}_{args.tag}.csv" if args.tag else f"{q}.csv")
        rows = pd.read_csv(out).to_dict("records") if out.exists() else []
        done = set().union(*[set(pd.read_csv(f).method) for f in folder.glob(f"{q}*.csv")])
        f0 = rolling.Fold(q, H, floor=True)
        test = rolling.load_frame(H, f0.test_start, f0.test_end)
        for years in sorted({s.get("train_years", 3.0) for s in specs.values()} | {3.0}):
            todo = {k: s for k, s in specs.items() if s.get("train_years", 3.0) == years and k not in done}
            need_base = years == 3.0 and not set(BASELINES) <= done and not args.configs
            if not todo and not need_base:
                continue
            fold = rolling.Fold(q, H, train_years=years, floor=True)
            fit = rolling.load_frame(H, fold.fit_start, fold.calibration_start,
                                     sample=rolling.exact_sample_fraction(fold, FIT_ROWS * 1.05))
            cal = rolling.load_frame(H, fold.calibration_start, fold.labels_end)
            log(f"screen {q} years={years}: fit {len(fit):,} test {len(test):,}")
            if need_base:
                r, _ = score(test, baseline_predictions(fit, test), q)
                rows += [{**x, "train_years": years} for x in r]
                done |= set(BASELINES)
                R.write_atomic(pd.DataFrame(rows), out)
            for name, spec in todo.items():
                p, info = fit_predict(spec, fit, cal, test)
                r, _ = score(test, {name: p}, q)
                rows.append({**r[0], **info, "train_years": years, "spec": json.dumps(spec)})
                done.add(name)
                R.write_atomic(pd.DataFrame(rows), out)
                log(f"  {name}: RMSE {r[0]['rmse_minutes']:.3f} MAE {r[0]['mae_minutes']:.3f} ({info['seconds']}s, trees {info['trees']})")
            del fit, cal


def candidates(args):
    t = pd.concat([pd.read_csv(f) for q in rolling.SCREEN_QUARTERS for f in sorted((OUT / "screening").glob(f"{q}*.csv"))],
                  ignore_index=True)
    t.to_csv(OUT / "screening.csv", index=False)
    if args.add_l1 or args.add_dist:  # add the best absolute-error configurations (mean screening MAE)
        cand = json.loads((OUT / "candidates.json").read_text())
        prefix, k = ("lightgbm L1 trial", args.add_l1) if args.add_l1 else ("lightgbm distribution", args.add_dist)
        n_expected = sum(n.startswith(prefix) for n in configs())
        fam = t[t.method.str.startswith(prefix)]
        assert fam.groupby("method").period.nunique().eq(len(rolling.SCREEN_QUARTERS)).all() and fam.method.nunique() == n_expected
        rank = fam.groupby("method").mae_minutes.mean().sort_values()
        for n in rank.index[:k]:
            cand["candidates"][n] = json.loads(fam[fam.method == n].spec.iloc[0])
        cand.setdefault("added_for_mae", [])
        cand["added_for_mae"] += [n for n in rank.index[:k] if n not in cand["added_for_mae"]]
        cand["screen_mae"] = t[t.spec.notna()].groupby("method").mae_minutes.mean().sort_values().to_dict()
        (OUT / "candidates.json").write_text(json.dumps(cand, indent=2))
        log(f"added for MAE: {cand['added_for_mae']}")
        return
    missing = set(configs()) | set(BASELINES)
    for q in rolling.SCREEN_QUARTERS:
        lacking = missing - set(t[t.period == q].method)
        assert not lacking, f"{q}: not screened {sorted(lacking)}"
    rank = t[t.spec.notna()].groupby("method")[OBJECTIVE].mean().sort_values()
    # first-pass shortlist only: absolute-loss and distribution models are added later with --add-l1 / --add-dist
    rank = rank[[not n.startswith(("lightgbm L1 trial", "lightgbm distribution")) for n in rank.index]]
    chosen = [n for n in rank.index if n.startswith("lightgbm tweedie")][:3]
    chosen += [n for n in rank.index if not n.startswith("lightgbm tweedie")]
    specs = {n: json.loads(t[t.method == n].spec.iloc[0]) for n in chosen}
    (OUT / "candidates.json").write_text(json.dumps(
        {"objective": OBJECTIVE, "screen_mean": rank.to_dict(), "candidates": specs}, indent=2))
    log(f"candidates: {chosen}")


def matrix_quarter(q, specs, with_baselines=True):
    f0 = rolling.Fold(q, H, floor=True)
    test = rolling.load_frame(H, f0.test_start, f0.test_end)
    preds, info, meta = {}, {}, {}
    for years in sorted({s.get("train_years", 3.0) for s in specs.values()} | ({3.0} if with_baselines else set())):
        fold = rolling.Fold(q, H, train_years=years, floor=True)
        fit = rolling.load_frame(H, fold.fit_start, fold.calibration_start,
                                 sample=rolling.exact_sample_fraction(fold, FIT_ROWS * 1.05))
        cal = rolling.load_frame(H, fold.calibration_start, fold.labels_end)
        log(f"{q} years={years}: fit {len(fit):,} calibration {len(cal):,} test {len(test):,}")
        if years == 3.0 and with_baselines:
            for name, p in baseline_predictions(fit, test).items():
                preds[name], meta[name] = p, {"train_years": years, "effective_years": round(fold.effective_years, 3)}
        for name, spec in specs.items():
            if spec.get("train_years", 3.0) != years:
                continue
            preds[name], info[name] = fit_predict(spec, fit, cal, test)
            meta[name] = {"train_years": years, "effective_years": round(fold.effective_years, 3)}
            log(f"  {name}: {info[name]['seconds']}s, trees {info[name]['trees']}")
        del fit, cal
    rows, units = score(test, preds, q)
    rows = pd.DataFrame([{**r, **meta[r["method"]], **info.get(r["method"], {})} for r in rows])
    return rows, units.assign(method=units.method.astype("category"))


def matrix(args):
    import fcntl
    specs = json.loads((OUT / "candidates.json").read_text())["candidates"]
    folder = OUT / "matrix"
    folder.mkdir(parents=True, exist_ok=True)
    order = args.quarters.split(",") if args.quarters else \
        [q for q in rolling.MATRIX_QUARTERS if q not in rolling.COVID_QUARTERS] + rolling.COVID_QUARTERS
    def missing_specs(done):  # candidates not yet in a finished quarter (added later, e.g. --add-l1)
        have = set(pd.read_csv(done).method) if done.exists() else set()
        return {k: v for k, v in specs.items() if k not in have}

    for q in order:
        done = folder / f"{q}.csv"
        if done.exists() and not missing_specs(done):
            continue
        fd = os.open(folder / f"{q}.lock", os.O_CREAT | os.O_WRONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            continue
        try:
            todo = missing_specs(done)
            if not todo:
                continue
            t = time.time()
            if done.exists():  # add the new candidates to a finished quarter
                rows, units = matrix_quarter(q, todo, with_baselines=False)
                old_units = pd.read_parquet(folder / f"{q}_units.parquet")
                units = pd.concat([old_units.assign(method=old_units.method.astype(str)),
                                   units.assign(method=units.method.astype(str))], ignore_index=True)
                units["method"] = units.method.astype("category")
                rows = pd.concat([pd.read_csv(done), rows], ignore_index=True)
            else:
                rows, units = matrix_quarter(q, specs)
            R.write_atomic(units, folder / f"{q}_units.parquet")
            R.write_atomic(rows, done)
            log(f"matrix {q} done in {time.time() - t:.0f}s ({len(todo)} groups)")
        except Exception:
            log(f"matrix {q} FAILED\n{traceback.format_exc()}")
        finally:
            os.close(fd)


def audition(args):
    metric = args.metric
    col = METRIC_COLUMN[metric]
    cand = json.loads((OUT / "candidates.json").read_text())
    ml = list(cand["candidates"])
    folder = OUT / "matrix"
    rows = pd.concat([pd.read_csv(f) for f in sorted(folder.glob("*Q?.csv"))], ignore_index=True)
    rows.to_csv(OUT / "matrix.csv", index=False)
    M = rows.pivot_table(index="method", columns="period", values=col, aggfunc="first")
    M = M[sorted(M.columns)]
    have = set(M.columns)

    (OUT / f"final_{metric}.json").unlink(missing_ok=True)
    rule_rows, frame_rows = [], []
    for frame, test_q in list(rolling.FRAMES.items()) + [("deploy", [])]:
        # One choice per test quarter (R.quarter_picks); deploy: the choice for the next quarter.
        sels = {q: R.labeled_by(H, q) for q in test_q}
        sel_all = sorted(set().union(*sels.values())) if test_q else list(rolling.SELECTABLE_QUARTERS)
        missing = sorted(set(sel_all + test_q) - have)
        if missing:
            log(f"frame {frame}: missing {missing}; skipped")
            continue
        assert not M.loc[ml + BASELINES, sel_all + test_q].isna().any().any(), f"frame {frame}: missing cells"
        if not test_q:
            start = str(pd.Period(sel_all[-1], "Q") + 1)
            for rule in R.SELECTION_RULES:
                rule_rows.append({"frame": frame, "supplementary": False, "rule": rule, "selection_list": ",".join(sel_all),
                                  "chosen": R.select_by_rule(rule, M.loc[ml, sel_all], start)})
            chosen = R.select_by_rule("mean", M.loc[ml, sel_all], start)
            best_base = R.select_by_rule("mean", M.loc[BASELINES, sel_all], start)
            (OUT / f"final_{metric}.json").write_text(json.dumps({"name": chosen, "spec": cand["candidates"][chosen],
                                                        "best_baseline": best_base, "selection_quarters": sel_all}, indent=2))
            continue
        for rule in R.SELECTION_RULES:
            picks = R.quarter_picks(M, ml, test_q, H, rule)
            chosen, by_quarter = R.describe_picks(picks)
            rule_rows.append({
                "frame": frame, "supplementary": frame == "2022", "rule": rule,
                "selection_list": ",".join(sels[test_q[0]]), "selection_last": ",".join(sels[test_q[-1]]),
                "chosen": chosen, "chosen_by_quarter": by_quarter,
                "best_in_hindsight": R.describe_picks({q: M.loc[ml, q].idxmin() for q in test_q})[0],
                "audition_regret": float(np.mean([M.loc[picks[q], q] - M.loc[ml, q].min() for q in test_q])),
                "chosen_test_metric": float(np.mean([M.loc[picks[q], q] for q in test_q]))})
        roles = {"ML (selected)": R.quarter_picks(M, ml, test_q, H),
                 "best baseline (selected)": R.quarter_picks(M, BASELINES, test_q, H),
                 "current practice": {q: CURRENT_PRACTICE for q in test_q}}
        units = R.pick_units(folder, roles, test_q)
        for ref in ["best baseline (selected)", "current practice"]:
            res = day_bootstrap(units, ref)
            for role, picks in roles.items():
                name, by_quarter = R.describe_picks(picks)
                rec = {"frame": frame, "supplementary": frame == "2022", "role": role, "method": name, "picks": by_quarter,
                       "reference": ref, "selection_quarters": len(sels[test_q[0]]),
                       "selection_quarters_last": len(sels[test_q[-1]]), "test_quarters": ",".join(test_q), **res[role]}
                sub = pd.concat([rows[(rows.method == picks[q]) & (rows.period == q)] for q in test_q])
                w = sub.flights
                rec.update(bias=float((sub.bias_minutes * w).sum() / w.sum()),
                           within_15=float((sub.within_15 * w).sum() / w.sum()),
                           mean_actual=float((sub.mean_actual * w).sum() / w.sum()))
                frame_rows.append(rec)
        log(f"frame {frame}: selected {R.describe_picks(roles['ML (selected)'])[1]}; "
            f"best baseline {R.describe_picks(roles['best baseline (selected)'])[0]}")
    pd.DataFrame(rule_rows).to_csv(OUT / f"audition_rules_{metric}.csv", index=False)
    pd.DataFrame(frame_rows).to_csv(OUT / f"frames_{metric}.csv", index=False)



# --- where the selected model beats the baselines: subgroups known before departure ----------------
CLEAN_FRAMES = ["2023", "2024", "2025", "2026H1"]


def subgroup_levels(test, estimate):
    """Pre-departure subgroups (never defined by the outcome)."""
    from flight_delay.baselines import weather_checklist_score
    hour = test.departure_hour.astype(float).to_numpy()
    month = test.month_of_year.astype(int).to_numpy()
    net = test.network_adverse_prev_3h.astype(float).fillna(0).to_numpy()
    return {
        "estimate": np.where(estimate > 0.5, "model estimates a delay", "model estimates on time"),
        "weather": np.where(weather_checklist_score(test).to_numpy() >= 1, "adverse weather at origin or destination",
                            "no adverse weather"),
        "network": np.select([net >= 7, net >= 3], ["7+ hubs with adverse weather (3 h)", "3-6 hubs"], "0-2 hubs"),
        "departure": np.select([hour < 12, hour < 17], ["morning", "afternoon"], "evening"),
        "season": np.select([np.isin(month, [12, 1, 2]), np.isin(month, [6, 7, 8])], ["winter", "summer"], "spring/fall"),
        "history": np.where(test.history_flight_n_flights.fillna(0).to_numpy() >= 20, "flight number with 20+ past flights",
                            "thin flight history (<20)"),
        "endpoints": np.where(test.origin_is_core.astype(bool).to_numpy() & test.destination_is_core.astype(bool).to_numpy(),
                              "hub to hub", "hub to non-hub airport"),
    }


def subgroups_quarter(q, name, spec):
    f0 = rolling.Fold(q, H, floor=True)
    test = rolling.load_frame(H, f0.test_start, f0.test_end)
    loaded = {}

    def windows(years):
        if years not in loaded:
            fold = rolling.Fold(q, H, train_years=years, floor=True)
            loaded[years] = (rolling.load_frame(H, fold.fit_start, fold.calibration_start,
                                                sample=rolling.exact_sample_fraction(fold, FIT_ROWS * 1.05)),
                             rolling.load_frame(H, fold.calibration_start, fold.labels_end))
        return loaded[years]

    years = spec.get("train_years") or 3.0
    fit, cal = windows(years)
    p_ml, info = fit_predict(spec, fit, cal, test)
    base = baseline_predictions(windows(3.0)[0], test)
    y = effective_minutes(test).to_numpy(dtype=float)
    known = ~np.isnan(y)
    err = {"ML": np.abs(p_ml - y)[known], **{b: np.abs(np.asarray(v, float) - y)[known] for b, v in base.items()}}
    levels = subgroup_levels(test, p_ml)
    frames = []
    for group, lev in levels.items():
        d = pd.DataFrame({"flight_date": test.flight_date.to_numpy()[known], "level": lev[known], **err})
        g = d.groupby(["level", "flight_date"]).agg(n=("ML", "size"), **{k: (k, "sum") for k in err}).reset_index()
        frames.append(g.assign(group=group))
    log(f"subgroups {q}: {name} ({info['seconds']}s)")
    return pd.concat(frames, ignore_index=True).assign(quarter=q, method=name)


def subgroups(args):
    """Retrain each clean test quarter's selected model (and the baselines) and keep per-day absolute
    errors by pre-departure subgroup."""
    import fcntl
    cand = json.loads((OUT / "candidates.json").read_text())["candidates"]
    f = pd.read_csv(OUT / "frames_mae.csv", dtype={"frame": str})
    picks = f[f.role.eq("ML (selected)") & f.reference.eq("best baseline (selected)")].picks
    chosen = dict(kv.split("=", 1) for cell in picks for kv in cell.split(";"))  # test quarter -> its pick
    folder = OUT / "subgroups"
    folder.mkdir(parents=True, exist_ok=True)
    for frame in CLEAN_FRAMES:
        for q in rolling.FRAMES[frame]:
            done = folder / f"{q}.parquet"
            if done.exists() and pd.read_parquet(done, columns=["method"]).method.iloc[0] == chosen[q]:
                continue
            fd = os.open(folder / f"{q}.lock", os.O_CREAT | os.O_WRONLY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            try:
                stale = done.exists() and pd.read_parquet(done, columns=["method"]).method.iloc[0] != chosen[q]
                if not done.exists() or stale:
                    R.write_atomic(subgroups_quarter(q, chosen[q], cand[chosen[q]]), done)
            except Exception:
                log(f"subgroups {q} FAILED\n{traceback.format_exc()}")
            finally:
                os.close(fd)


def subgroup_report(args, n_boot=2000, seed=718):
    """Pooled over the clean test years: MAE of the selected model, the schedule and the best baseline per
    subgroup, with paired day-bootstrap intervals for the differences."""
    folder = OUT / "subgroups"
    d = pd.concat([pd.read_parquet(f) for f in sorted(folder.glob("*.parquet"))], ignore_index=True)
    f = pd.read_csv(OUT / "frames_mae.csv", dtype={"frame": str})
    picks = f[f.role.eq("best baseline (selected)") & f.reference.eq("best baseline (selected)")].picks
    base_of = dict(kv.split("=", 1) for cell in picks for kv in cell.split(";"))  # quarter -> best baseline
    d["BASE"] = np.nan
    for q, b in base_of.items():
        at = d.quarter.eq(q)
        d.loc[at, "BASE"] = d.loc[at, b]
    assert d.BASE.notna().all(), "a subgroup quarter has no best-baseline pick"
    base, base_name = "BASE", " / ".join(sorted({base_of[q] for q in d.quarter.unique()}))
    rows = []
    days = pd.Index(sorted(d.flight_date.unique()))
    w = np.random.default_rng(seed).multinomial(len(days), np.full(len(days), 1 / len(days)), size=n_boot)
    total_n = d[d.group == "estimate"].n.sum()
    for (group, level), g in d.groupby(["group", "level"]):
        g = g.groupby("flight_date")[["n", "ML", CURRENT_PRACTICE, base]].sum().reindex(days, fill_value=0)
        n = w @ g.n.to_numpy()
        mae = {k: (w @ g[k].to_numpy()) / np.maximum(n, 1) for k in ["ML", CURRENT_PRACTICE, base]}
        tot = g.sum()
        row = {"group": group, "level": level, "flights": int(tot.n), "share": float(tot.n / total_n),
               "mae_ml": float(tot.ML / tot.n), "mae_schedule": float(tot[CURRENT_PRACTICE] / tot.n),
               "mae_best_baseline": float(tot[base] / tot.n), "best_baseline": base_name}
        for tag, ref in [("schedule", CURRENT_PRACTICE), ("baseline", base)]:
            dlt = mae["ML"] - mae[ref]
            row.update({f"diff_vs_{tag}": float((tot.ML - tot[ref]) / tot.n), f"diff_vs_{tag}_ci_low": float(np.quantile(dlt, .025)),
                        f"diff_vs_{tag}_ci_high": float(np.quantile(dlt, .975)),
                        f"pct_vs_{tag}": float((tot.ML - tot[ref]) / tot[ref])})
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["group", "level"])
    out.to_csv(OUT / "subgroups_mae.csv", index=False)
    print(out.round(3).to_string())

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["screen", "candidates", "matrix", "audition", "subgroups", "subgroup_report"])
    parser.add_argument("--quarters")
    parser.add_argument("--add-l1", type=int, default=0, help="candidates: add the K best absolute-error trials")
    parser.add_argument("--add-dist", type=int, default=0, help="candidates: add the K best distribution models")
    parser.add_argument("--configs", help="screen: comma-separated configuration names (parallel screening)")
    parser.add_argument("--tag", help="screen: output file suffix for this process")
    parser.add_argument("--metric", choices=["mae", "rmse"], default="mae", help="audition: selection metric")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"screen": screen, "candidates": candidates, "matrix": matrix, "audition": audition, "subgroups": subgroups,
     "subgroup_report": subgroup_report}[args.stage](args)


if __name__ == "__main__":
    main()
