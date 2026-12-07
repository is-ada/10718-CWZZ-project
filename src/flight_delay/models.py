"""ML models for P(disrupted) on both horizons, sharing one feature matrix.

Every model predicts the decision outcome directly: P(cancelled, diverted or
arrival >= 60 min late). Inputs are the released schedule/history/weather
features plus flight_delay.ml_features extras, all available at prediction time.
Excluded on purpose: ``year`` (would extrapolate), ``carrier_dot_id`` (duplicates
carrier) and ``flight_number`` (a label-like high-cardinality ID; its history
enters through the flight-level rates instead).
"""
from __future__ import annotations

import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .baselines import ADVERSE_CONDITIONS, departure_minutes, weather_checklist_score
from .evaluation import effective_minutes
from .features import HISTORY_FEATURES
from .ml_features import extra_columns
from .weather import WEATHER_FEATURES

CATEGORICAL = ["carrier", "origin", "destination"]
SCHEDULE = ["scheduled_elapsed_minutes", "distance_miles", "month_of_year", "day_of_week", "day_of_month",
            "departure_hour", "arrival_hour", "is_weekend", "origin_is_core", "destination_is_core"]


def _hhmm_minutes(values):
    hhmm = pd.to_numeric(values, errors="coerce")
    return (hhmm // 100) * 60 + hhmm % 100


def model_matrix(df, horizon, history_only=False):
    """Numeric/categorical design matrix; NaN marks missing (no imputation here)."""
    X = {"dep_minutes": departure_minutes(df), "arr_minutes": _hhmm_minutes(df.scheduled_arrival_hhmm)}
    for c in SCHEDULE:
        X[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in HISTORY_FEATURES:
        X[c] = df[c].astype(float)
    if not history_only:
        suffix = "_b" if horizon == "booking" else "_t"
        for c in extra_columns(horizon):
            X[c.removesuffix(suffix)] = df[c].astype(float)
    if horizon == "travel_day":
        for c in ["weather_age_minutes", "weather_missing", *WEATHER_FEATURES]:
            for side in ["origin", "destination"]:
                X[f"{side}_{c}"] = pd.to_numeric(df[f"{side}_{c}"].astype("float"), errors="coerce")
        for side in ["origin", "destination"]:
            X[f"{side}_checklist"] = sum(rule(df, side).astype(int) for rule in ADVERSE_CONDITIONS.values())
        X["checklist_total"] = weather_checklist_score(df)
    for c in CATEGORICAL:
        X[c] = df[c].astype(str)
    return pd.DataFrame({k: np.asarray(v) for k, v in X.items()}, index=df.index)


def numeric_columns(X):
    return [c for c in X.columns if c not in CATEGORICAL]


class LGBM:
    """LightGBM binary classifier; categories frozen at fit time (unseen -> missing)."""

    def __init__(self, params=None, n_estimators=2000, early_stopping=100, threads=None, seed=718):
        threads = threads or int(os.environ.get("CWZZ_THREADS", 12))
        self.params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 200,
                       "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
                       "max_cat_to_onehot": 4, "cat_smooth": 10, "verbose": -1, "num_threads": threads, "seed": seed,
                       **(params or {})}
        self.n_estimators, self.early_stopping = n_estimators, early_stopping

    def _frame(self, X):
        X = X.copy()
        for c in CATEGORICAL:
            X[c] = pd.Categorical(X[c], categories=self.categories[c])
        return X

    def fit(self, X, y, X_valid=None, y_valid=None):
        self.categories = {c: sorted(X[c].unique()) for c in CATEGORICAL}
        train = lgb.Dataset(self._frame(X), y, categorical_feature=CATEGORICAL, free_raw_data=True)
        callbacks, valid = [], []
        if X_valid is not None and self.early_stopping:
            valid = [lgb.Dataset(self._frame(X_valid), y_valid, reference=train)]
            callbacks = [lgb.early_stopping(self.early_stopping, verbose=False)]
        self.booster = lgb.train(self.params, train, self.n_estimators, valid_sets=valid, callbacks=callbacks)
        self.best_iteration = self.booster.best_iteration or self.n_estimators
        return self

    def predict(self, X):
        return self.booster.predict(self._frame(X), num_iteration=self.best_iteration)

    def importance(self):
        gain = self.booster.feature_importance("gain", iteration=self.best_iteration)
        return pd.Series(gain / gain.sum(), index=self.booster.feature_name()).sort_values(ascending=False)


class SklearnModel:
    """Logistic regression / random forest / MLP on the same matrix.

    Numeric: median imputation + missing indicators (fit on training data only),
    clipped to the training 0.1-99.9 percentiles (outliers), standardized.
    Categorical: one-hot (carriers/airports with < 1,000 training flights pooled).
    """

    def __init__(self, kind, **params):
        self.kind, self.params = kind, params

    def fit(self, X, y, *_):
        num = numeric_columns(X)
        self.low, self.high = X[num].quantile(0.001), X[num].quantile(0.999)
        prep = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=1000), CATEGORICAL)],
            sparse_threshold=0.0 if self.kind == "mlp" else 0.3)
        if self.kind == "logistic":
            model = LogisticRegression(C=self.params.get("C", 1.0), max_iter=1000)
        elif self.kind == "forest":
            model = RandomForestClassifier(n_estimators=self.params.get("n_estimators", 200),
                                           min_samples_leaf=self.params.get("min_samples_leaf", 200),
                                           max_features=self.params.get("max_features", "sqrt"),
                                           n_jobs=int(os.environ.get("CWZZ_THREADS", 12)), random_state=718)
        elif self.kind == "mlp":
            model = MLPClassifier(hidden_layer_sizes=self.params.get("hidden", (128, 64)), alpha=self.params.get("alpha", 1e-4),
                                  batch_size=4096, learning_rate_init=1e-3, max_iter=self.params.get("max_iter", 30),
                                  early_stopping=True, n_iter_no_change=4, random_state=718)
        else:
            raise ValueError(self.kind)
        self.pipeline = make_pipeline(prep, model)
        self.num = num
        self.pipeline.fit(self._clip(X), y)
        return self

    def _clip(self, X):
        X = X.copy()
        X[self.num] = X[self.num].clip(self.low, self.high, axis=1)
        return X

    def predict(self, X):
        return self.pipeline.predict_proba(self._clip(X))[:, 1]


def target(df, kind="binary"):
    """Training target. ``binary``: disrupted (cancelled, diverted or arrival >= 60 min late).
    ``minutes``: effective minutes (arrival lateness, early = 0; cancelled/diverted =
    evaluation.NO_ARRIVAL_MINUTES), for regression objectives such as Tweedie."""
    if kind == "binary":
        known = df.disrupted.notna()
        return known, df.loc[known, "disrupted"].astype(int).to_numpy()
    if kind == "minutes":
        y = effective_minutes(df)
        known = y.notna()
        return known, y[known].to_numpy(dtype=float)
    raise ValueError(kind)
