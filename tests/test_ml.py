import numpy as np
import pandas as pd
import pytest

from flight_delay.evaluation import add_outcome, recall_at_fpr, threshold_for_fpr, warnings_at_threshold
from flight_delay.ml_features import holiday_days, us_holidays
from flight_delay.rolling import Fold


def frame(disrupted, dates=None):
    n = len(disrupted)
    df = pd.DataFrame({"flight_id": [f"f{i}" for i in range(n)],
                       "flight_date": dates or ["2025-01-01"] * n,
                       "is_cancelled": [1 if d == 1 else 0 for d in disrupted], "is_diverted": 0,
                       "delay_class": [None if d in (1, None) else 0 for d in disrupted]})
    return add_outcome(df)


def test_threshold_for_fpr_sets_false_alarm_rate_on_negatives():
    df = frame([0] * 20 + [1] * 5)
    score = np.r_[np.arange(20) / 20, np.ones(5)]  # negatives 0.00..0.95, positives 1
    tau = threshold_for_fpr(df, score, 0.05)
    assert tau == pytest.approx(0.95)  # exactly 1 of 20 negatives at or above
    summary, positives = warnings_at_threshold(df, score, tau)
    assert summary["false_alarm_rate"] == pytest.approx(1 / 20)
    assert summary["recall"] == 1.0 and summary["precision"] == pytest.approx(5 / 6)
    assert len(positives) == 5 and positives.warned.eq(1).all()


def test_warnings_have_no_daily_quota():
    # a bad day: every flight is risky and warned; a calm day: nobody is
    df = frame([1, 1, 0, 0, 0, 0], dates=["2025-01-01"] * 3 + ["2025-01-02"] * 3)
    score = np.array([.9, .9, .9, .1, .1, .1])
    summary, _ = warnings_at_threshold(df, score, 0.5)
    assert summary["max_daily_warning_share"] == 1.0
    assert summary["days_with_over_20pct_warned"] == 1
    assert summary["recall"] == 1.0 and summary["false_alarm_rate"] == pytest.approx(1 / 4)


def test_unknown_outcomes_are_warned_but_not_scored():
    df = frame([1, 0, None])
    summary, positives = warnings_at_threshold(df, np.array([.9, .1, .9]), 0.5)
    assert summary["warning_rate"] == pytest.approx(2 / 3)  # warning counted for the traveler
    assert summary["precision"] == 1.0 and summary["recall"] == 1.0
    assert len(positives) == 1


def test_recall_at_fpr_is_threshold_free():
    df = frame([0] * 100 + [1] * 10)
    rng = np.random.default_rng(0)
    score = np.r_[rng.uniform(0, 1, 100), rng.uniform(0.5, 1.5, 10)]
    a = recall_at_fpr(df, score)[0]["recall"]
    b = recall_at_fpr(df, 3 * score + 7)[0]["recall"]  # monotone transform: same ranking
    assert a == b


@pytest.mark.parametrize("horizon,lag", [("travel_day", 90), ("booking", 120)])
def test_fold_windows_respect_label_lag(horizon, lag):
    f = Fold("2025Q1", horizon, train_years=2)
    assert f.test_start == pd.Timestamp("2025-01-01") and f.test_end == pd.Timestamp("2025-04-01")
    assert (f.test_start - f.labels_end).days == lag
    assert (f.labels_end - f.calibration_start).days == 91
    assert f.fit_start < f.calibration_start
    assert abs((f.calibration_start - f.fit_start).days - 730.5) <= 1
    assert Fold("2016Q3", horizon, train_years=5).fit_start == pd.Timestamp("2016-01-01")


def test_holidays_and_signed_distance():
    h = us_holidays([2025])
    assert pd.Timestamp("2025-11-27") in h  # Thanksgiving: 4th Thursday
    assert pd.Timestamp("2025-05-26") in h  # Memorial Day: last Monday
    assert pd.Timestamp("2025-09-01") in h  # Labor Day: first Monday
    d = holiday_days(["2025-11-25", "2025-11-27", "2025-11-30", "2025-02-15", "2025-12-31"])
    assert d.tolist() == [-2, 0, 3, 15, -1]


def _run_ml():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_ml.py"
    spec = importlib.util.spec_from_file_location("run_ml", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_choose_threshold_rule_picks_window_closest_to_target():
    R = _run_ml()
    folds = pd.DataFrame({"method": ["m"] * 2 + ["other"] * 2,
                          "false_alarm_rate": [0.02, 0.10, 0.05, 0.05],
                          "last_year_quarter::false_alarm_rate": [0.045, 0.06, 0.5, 0.5],
                          "last_year::false_alarm_rate": [0.03, 0.08, 0.05, 0.05]})
    rule, deviation = R.choose_threshold_rule(folds, "m")
    assert rule == "last_year_quarter"
    assert deviation["recent"] == pytest.approx(0.04)


def test_pooled_reports_every_warning_rule():
    R = _run_ml()
    days = pd.date_range("2025-01-01", periods=10).repeat(10)
    rng = np.random.default_rng(1)
    units = {name: pd.DataFrame({"flight_date": days, "warned": rng.integers(0, 2, 100).astype(float),
                                 "warned_in_period": rng.integers(0, 2, 100).astype(float)}) for name in ["a", "b"]}
    out = R.pooled(units, "travel_day", "a").set_index("method")
    assert {"value", "in_period_value", "in_period_diff_ci_low"} <= set(out.columns)
    assert out.loc["b", "value"] == pytest.approx(units["b"].warned.mean())
