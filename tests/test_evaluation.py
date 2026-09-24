import numpy as np
import pandas as pd
import pytest

from flight_delay.baselines import departure_minutes, weather_checklist_score
from flight_delay.evaluation import (add_outcome, brier_scores, choice_sets, choice_top1, daily_precision_at,
                                     day_bootstrap, disruption_probability)


def frame(**columns):
    df = pd.DataFrame(columns)
    if "is_diverted" not in df:
        df["is_diverted"] = 0
    return add_outcome(df)


def test_outcome_definition():
    df = frame(is_cancelled=[1, 0, 0, 0, 0], is_diverted=[0, 1, 0, 0, 0],
               delay_class=[None, None, 2, 1, None], delay_label_eligible=[False, False, True, True, False])
    assert df.disrupted.tolist()[:4] == [1.0, 1.0, 1.0, 0.0]
    assert np.isnan(df.disrupted.iloc[4])  # completed but no arrival delay: unknown


def test_disruption_probability():
    p = pd.DataFrame({"p_cancelled": [0.1], "p_delay_ge60": [0.2]})
    assert disruption_probability(p).iloc[0] == pytest.approx(0.1 + 0.9 * 0.2)


def sets_frame():
    df = frame(flight_id=["a", "b", "c", "d", "e", "f"],
               origin=["X"] * 5 + ["Y"], destination=["Z"] * 6,
               flight_date=pd.to_datetime(["2025-01-01"] * 3 + ["2025-01-02"] * 2 + ["2025-01-01"]),
               is_cancelled=[0, 1, 0, 0, 0, 0], delay_class=[2, None, 0, 0, 2, 0],
               delay_label_eligible=[True, False, True, True, True, True])
    return choice_sets(df)


def test_choice_sets_drop_singletons():
    sets = sets_frame()
    assert sorted(sets.flight_id) == list("abcde")
    assert sets.choice_set.nunique() == 2


def test_choice_top1_and_references():
    sets = sets_frame()
    risk = pd.Series([0.9, 0.5, 0.1, 0.2, 0.3], index=sets.index)
    result = choice_top1(sets, risk)[0]
    assert result["picked_disruption_rate"] == 0.0  # picks c and d
    assert result["uninformed_pick_rate"] == pytest.approx((2 / 3 + 1 / 2) / 2)
    assert result["oracle_pick_rate"] == 0.0


def test_choice_ties_use_tiebreak_then_flight_id():
    sets = sets_frame()
    tied = np.zeros(len(sets))
    # No tiebreak: flight_id order picks a (disrupted) and d (not disrupted).
    assert choice_top1(sets, tied)[0]["picked_disruption_rate"] == 0.5
    # Tiebreak prefers larger values of the key when ascending=False.
    key = pd.Series([0, 0, 1, 0, 1], index=sets.index).values
    assert choice_top1(sets, tied, [(key, False)])[0]["picked_disruption_rate"] == 0.5  # c ok, e disrupted
    assert choice_top1(sets, tied, [(key, True)])[0]["picked_disruption_rate"] == 0.5  # a disrupted, d ok


def test_daily_precision_at_takes_ceil_per_day():
    df = frame(flight_id=[f"{i:02d}" for i in range(30)],
               flight_date=["d1"] * 20 + ["d2"] * 10,
               is_cancelled=[0] * 30, delay_class=[2] * 2 + [0] * 18 + [0] * 9 + [2],
               delay_label_eligible=[True] * 30)
    risk = np.r_[np.linspace(1, 0, 20), np.linspace(0, 1, 10)]
    result = daily_precision_at(df, risk, fraction=0.05)[0]
    assert result["flagged"] == 2  # ceil(1.0) on each day
    assert result["precision"] == 1.0 and result["recall"] == pytest.approx(2 / 3)


def test_brier_scores():
    df = frame(is_cancelled=[1, 0], delay_class=[None, 0], delay_label_eligible=[False, True])
    probs = pd.DataFrame({"p_cancelled": [0.5, 0.0], "p_delay_lt15": [1 / 3, 1.0],
                          "p_delay_15_59": [1 / 3, 0.0], "p_delay_ge60": [1 / 3, 0.0]})
    out = brier_scores(df, probs)
    assert out["cancel_brier"] == pytest.approx(0.125)
    assert out["delay_brier"] == 0.0 and out["delay_rows"] == 1


def test_departure_minutes_and_checklist():
    X = pd.DataFrame({"scheduled_departure_hhmm": ["0630", "2359"]})
    assert departure_minutes(X).tolist() == [390, 1439]
    weather = {}
    for side in ["origin", "destination"]:
        weather.update({f"{side}_wind_speed_mps": [15, 1], f"{side}_wind_gust_mps": [None, 1],
                        f"{side}_visibility_km": [10, 0.5], f"{side}_ceiling_m": [None, 1000],
                        f"{side}_thunderstorm": [None, False], f"{side}_freezing_precipitation": [False, None],
                        f"{side}_snow": [True, False]})
    assert weather_checklist_score(pd.DataFrame(weather)).tolist() == [4, 2]


def test_unknown_outcomes_do_not_change_the_decision():
    sets = sets_frame()
    sets.loc[sets.flight_id == "c", "disrupted"] = np.nan  # c is the pick in set 0
    risk = pd.Series([0.9, 0.5, 0.1, 0.2, 0.3], index=sets.index)
    summary, picks = choice_top1(sets, risk)
    assert summary["picks_unscored_unknown_outcome"] == 1 and picks.flight_id.tolist() == ["d"]
    df = frame(flight_id=list("abcd"), flight_date=["d"] * 4, is_cancelled=[0] * 4,
               delay_class=[None, 2, 0, 0], delay_label_eligible=[False, True, True, True])
    summary, flagged = daily_precision_at(df, [0.9, 0.8, 0.1, 0.0], fraction=0.5)
    assert summary["flights"] == 4 and flagged.flight_id.tolist() == ["b"]  # k = 2 of 4; a unscored


def test_day_bootstrap_paired_difference():
    a = pd.DataFrame({"flight_date": ["d1", "d2", "d3"] * 10, "disrupted": [1.0, 0.0, 0.0] * 10})
    b = a.assign(disrupted=0.0)
    out = day_bootstrap({"a": a, "b": b}, reference="a", n=200)
    assert out["b"]["diff_ci_high"] <= 0 and out["a"]["ci_low"] <= 1 / 3 <= out["a"]["ci_high"]
