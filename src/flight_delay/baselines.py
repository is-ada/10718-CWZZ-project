"""Non-ML and simple-ML baselines scored with flight_delay.evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import empirical_probabilities
from .evaluation import DELAY_PROBABILITIES, disruption_probability

# --- A. Non-ML -------------------------------------------------------------

def historical_frequency(X):
    """The flight number's recent record, turned into probabilities.

    Flight-number rates (>= 20 past operations) back off to route, then carrier
    (>= 100), then the global rate, each smoothed toward the global rate.
    ``p_disrupted`` is the major-disruption frequency (cancelled or >= 60 min late);
    ``p_not_on_time`` is the published-style statistic (cancelled or >= 15 min late)
    that travel sites display as an on-time percentage.
    """
    probabilities = empirical_probabilities(X)
    probabilities["p_disrupted"] = disruption_probability(probabilities)
    probabilities["p_not_on_time"] = 1 - (1 - probabilities.p_cancelled) * probabilities.p_delay_lt15
    return probabilities


def historical_mean_delay(X, min_flight_history=20, min_route_history=100):
    """Non-ML minutes baseline: the flight number's average arrival delay in the lagged 30-day window
    (what travel sites summarize as "often delayed by 30+ min"), backing off to route, carrier and
    all flights with the same thresholds as ``empirical_probabilities``. It is a signed mean (early
    arrivals count negative) and ignores cancellations."""
    estimate = X.history_global_mean_arrival_delay_minutes.astype(float).fillna(0.0)
    for level, minimum in [("carrier", min_route_history), ("route", min_route_history), ("flight", min_flight_history)]:
        n = X[f"history_{level}_n_completed"].astype(float)
        m = X[f"history_{level}_mean_arrival_delay_minutes"].astype(float)
        estimate = estimate.where(~(n.ge(minimum) & m.notna()), m)
    return estimate


def expected_minutes(probabilities, class_minutes, no_arrival_minutes, divert_rate=0.0):
    """Expected effective minutes from cancellation and 3-class delay probabilities:
    P(no arrival) * L + (1 - P(no arrival)) * sum_k P(class k) * mean lateness of class k (fit window),
    with P(no arrival) = P(cancel) + the fit window's diversion rate (the logistic baseline does not
    model diversions)."""
    p_gone = (probabilities["p_cancelled"] + divert_rate).clip(upper=1.0)
    completed = sum(probabilities[c] * class_minutes[k] for k, c in enumerate(DELAY_PROBABILITIES))
    return p_gone * no_arrival_minutes + (1 - p_gone) * completed


def departure_minutes(X):
    hhmm = X.scheduled_departure_hhmm.astype(float)
    return (hhmm // 100) * 60 + hhmm % 100


def _flag(values):
    return values.astype("boolean").fillna(False).astype(bool)


ADVERSE_CONDITIONS = {
    "wind >= 12 m/s": lambda X, s: X[f"{s}_wind_speed_mps"].ge(12),
    "gust >= 18 m/s": lambda X, s: X[f"{s}_wind_gust_mps"].ge(18),
    "visibility < 1.6 km": lambda X, s: X[f"{s}_visibility_km"].lt(1.6),
    "ceiling < 300 m": lambda X, s: X[f"{s}_ceiling_m"].lt(300),
    "thunderstorm": lambda X, s: _flag(X[f"{s}_thunderstorm"]),
    "freezing precipitation": lambda X, s: _flag(X[f"{s}_freezing_precipitation"]),
    "snow": lambda X, s: _flag(X[f"{s}_snow"]),
}


def weather_checklist_score(X):
    """Number of adverse conditions (FAA IFR / hazard style) observed at either end.

    Thresholds follow flight_delay.dataset.weather_checklist (low IFR ceiling and
    visibility, strong wind/gusts, thunderstorm, freezing precipitation) plus snow.
    """
    return sum(rule(X, side).astype(int) for side in ["origin", "destination"]
               for rule in ADVERSE_CONDITIONS.values())


# --- C. Simple ML: logistic regression on a handful of features --------------

HISTORY = ["cancel_rate", "delay_ge60_rate", "delay_15_59_rate"]


def lr_features(X, weather=False):
    """A handful of interpretable features; weather only on the travel-day horizon."""
    freq = empirical_probabilities(X)
    F = pd.DataFrame(index=X.index)
    F["freq_cancel"] = freq.p_cancelled
    F["freq_ge60"] = freq.p_delay_ge60
    F["freq_15_59"] = freq.p_delay_15_59
    F["log_flight_history"] = np.log1p(X.history_flight_n_flights.fillna(0))
    hour = X.departure_hour.astype(float)
    F["dep_hour"] = hour
    F["dep_hour_sq"] = hour ** 2
    F["log_distance"] = np.log(X.distance_miles.astype(float).clip(lower=1))
    F["winter"] = X.month_of_year.isin([12, 1, 2]).astype(int)
    F["summer"] = X.month_of_year.isin([6, 7, 8]).astype(int)
    F["weekend"] = X.is_weekend.astype(int)
    if weather:
        for side in ["origin", "destination"]:
            for name, rule in ADVERSE_CONDITIONS.items():
                F[f"{side} {name}"] = rule(X, side).astype(int)
            F[f"{side}_weather_missing"] = X[f"{side}_weather_missing"].astype(int)
            F[f"{side}_precip_mm"] = X[f"{side}_precipitation_mm"].fillna(0).clip(upper=25)
    return F.astype(float)


class LogisticBaseline:
    """Binary cancellation LR + multinomial conditional-delay LR, fit on train only.

    10 encoded columns from 7 feature families (28 with the travel-day weather block).
    """

    def __init__(self, weather=False, C=1.0):
        self.weather = weather
        make = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=500))
        self.cancel, self.delay = make(), make()

    def fit(self, train):
        F = lr_features(train, self.weather)
        self.cancel.fit(F, train.is_cancelled.astype(int))
        eligible = train.delay_label_eligible.astype(bool) & train.delay_class.notna()
        self.delay.fit(F[eligible], train.loc[eligible, "delay_class"].astype(int))
        return self

    def predict(self, X):
        F = lr_features(X, self.weather)
        out = pd.DataFrame(index=X.index)
        out["p_cancelled"] = self.cancel.predict_proba(F)[:, 1]
        out[DELAY_PROBABILITIES] = self.delay.predict_proba(F)
        out["p_disrupted"] = disruption_probability(out)
        return out
