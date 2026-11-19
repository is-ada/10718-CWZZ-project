"""Revised evaluation: effective minutes, choice-set regret, minutes targets, multi-split selection."""
import numpy as np
import pandas as pd
import pytest

from flight_delay.evaluation import NO_ARRIVAL_MINUTES, add_outcome, choice_sets, choice_top1, effective_minutes
from flight_delay.models import target
from flight_delay.rolling import FIT_FLOOR, FRAMES, SELECTABLE_QUARTERS, COVID_QUARTERS, Fold, window_rows


def frame(**columns):
    df = pd.DataFrame(columns)
    if "is_diverted" not in df:
        df["is_diverted"] = 0
    return add_outcome(df)


def test_effective_minutes_counts_early_as_zero_and_no_arrival_as_L():
    df = frame(is_cancelled=[0, 0, 1, 0, 0], is_diverted=[0, 0, 0, 1, 0],
               delay_class=[0, 2, None, None, None], delay_label_eligible=[True, True, False, False, False],
               arrival_delay_minutes=[-12.0, 75.0, None, None, None])
    m = effective_minutes(df)
    assert m.tolist()[:4] == [0.0, 75.0, NO_ARRIVAL_MINUTES, NO_ARRIVAL_MINUTES]
    assert effective_minutes(df, 60).iloc[1] == 60  # a delay never costs more than not arriving
    assert np.isnan(m.iloc[4])  # completed without arrival record: unknown, as for `disrupted`
    assert effective_minutes(df, 180).iloc[2] == 180
    known, y = target(df, "minutes")
    assert known.tolist() == [True, True, True, True, False] and y.tolist() == [0, 75, NO_ARRIVAL_MINUTES, NO_ARRIVAL_MINUTES]
    known, y = target(df, "binary")
    assert y.tolist() == [0, 1, 1, 1]


def regret_sets():
    # set 1 (X->Z, day 1): a late 45 min (not disrupted), b cancelled, c on time
    # set 2 (X->Z, day 2): d 70 min late, e 300 min late: both disrupted, d is the better choice
    df = frame(flight_id=list("abcde"), origin=["X"] * 5, destination=["Z"] * 5,
               flight_date=pd.to_datetime(["2025-01-01"] * 3 + ["2025-01-02"] * 2),
               is_cancelled=[0, 1, 0, 0, 0], delay_class=[1, None, 0, 2, 2],
               delay_label_eligible=[True, False, True, True, True],
               arrival_delay_minutes=[45.0, None, -3.0, 70.0, 300.0])
    return choice_sets(df)


def test_regret_binary_equals_picked_minus_oracle_and_minutes_separates_bad_days():
    sets = regret_sets()
    # risk picks a (45 min) in set 1 and e (300 min) in set 2
    summary, picks = choice_top1(sets, pd.Series([0.1, 0.9, 0.5, 0.8, 0.2], index=sets.index))
    assert summary["binary_regret"] == pytest.approx(summary["picked_disruption_rate"] - summary["oracle_pick_rate"])
    assert summary["binary_regret"] == 0.0  # set 2: every option disrupted -> no binary regret
    assert picks.set_index("flight_id").minutes_regret.to_dict() == {"a": 45.0, "e": 230.0}
    assert summary["minutes_regret"] == pytest.approx((45 + 230) / 2)
    # random pick: set 1 mean(45, 420, 0) - 0 ; set 2 mean(70, 300) - 70
    assert summary["uninformed_minutes_regret"] == pytest.approx(((45 + 420 + 0) / 3 + (185 - 70)) / 2)
    assert picks.set_index("flight_id").minutes_regret_L180.to_dict() == {"a": 45.0, "e": 110.0}  # 300 capped at 180
    _, better = choice_top1(sets, pd.Series([0.1, 0.9, 0.5, 0.2, 0.8], index=sets.index))
    assert better.set_index("flight_id").minutes_regret["d"] == 0.0


def test_floor_starts_training_after_full_history():
    f = Fold("2019Q1", "travel_day", train_years=5, floor=True)
    assert f.fit_start == FIT_FLOOR["travel_day"] and 1.2 < f.effective_years < 1.3
    assert Fold("2024Q1", "booking", 5, floor=True).fit_start == Fold("2024Q1", "booking", 5).fit_start
    assert window_rows("2024-01-01", "2025-01-01") == pytest.approx(6.58e6, rel=0.02)


def test_frames_never_select_on_test_year_or_covid():
    for name, test_q in FRAMES.items():
        sel = [q for q in SELECTABLE_QUARTERS if q < test_q[0]]
        assert sel and not set(sel) & set(test_q) and not set(sel) & set(COVID_QUARTERS)
    assert [q for q in SELECTABLE_QUARTERS if q < FRAMES["2022"][0]] == ["2019Q1", "2019Q2", "2019Q3", "2019Q4"]


def _run_ml():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_ml.py"
    spec = importlib.util.spec_from_file_location("run_ml", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_selection_rules():
    R = _run_ml()
    # lower is better; quarters oldest -> newest
    loss = pd.DataFrame({"2022Q1": [1.0, 2.0, 1.5], "2022Q2": [1.0, 2.0, 1.5], "2022Q3": [5.0, 1.0, 1.6],
                         "2022Q4": [5.0, 1.0, 1.6], "2023Q1": [5.0, 1.0, 1.6]}, index=["a", "b", "c"])
    assert R.select_by_rule("mean", loss, "2023Q2") == "b"       # means a 3.4, b 1.4, c 1.56
    assert R.select_by_rule("last_year", loss, "2023Q2") == "b"
    assert R.select_by_rule("recency", loss, "2023Q2") == "b"
    assert R.select_by_rule("worst", loss, "2023Q2") == "c"      # worst-quarter regret a 4.0, b 1.0, c 0.6
    assert R.select_by_rule("mean", loss[["2022Q1", "2022Q2"]], "2022Q3") == "a"


@pytest.mark.parametrize("horizon", ["travel_day", "booking"])
def test_selection_quarters_are_published_before_the_test_year(horizon):
    R = _run_ml()
    for name, test_q in FRAMES.items():
        sel = R.labeled_by(horizon, test_q[0])
        cutoff = Fold(test_q[0], horizon).labels_end
        assert sel and all((pd.Period(q, "Q") + 1).start_time <= cutoff for q in sel)
        assert not set(sel) & set(COVID_QUARTERS)
    assert R.labeled_by(horizon, "2023Q1")[-1] == ("2022Q3" if horizon == "travel_day" else "2022Q2")


@pytest.mark.parametrize("horizon", ["travel_day", "booking"])
def test_validation_quarters_for_every_test_quarter(horizon):
    """Per-quarter selection: the validation set of each test quarter is every non-COVID quarter
    published when that quarter's model is built, and nothing later."""
    R = _run_ml()
    for test_q in FRAMES.values():
        for q in test_q:
            sel = R.labeled_by(horizon, q)
            cutoff = Fold(q, horizon).labels_end
            assert sel and all(s < q for s in sel) and not set(sel) & set(COVID_QUARTERS)
            assert all((pd.Period(s, "Q") + 1).start_time <= cutoff for s in sel)
            later = [s for s in SELECTABLE_QUARTERS if s > sel[-1]]
            assert not later or (pd.Period(later[0], "Q") + 1).start_time > cutoff  # largest published set
    assert len(R.labeled_by("travel_day", "2025Q1")) == 15 and R.labeled_by("travel_day", "2025Q1")[-1] == "2024Q3"
    assert len(R.labeled_by("travel_day", "2025Q2")) == 16


def test_quarter_picks_ignore_the_test_quarter_and_unpublished_quarters():
    R = _run_ml()
    quarters = list(SELECTABLE_QUARTERS)
    loss = pd.DataFrame(1.0, index=["a", "b"], columns=quarters)
    loss.loc["b"] = 2.0                                    # a is better on every published quarter
    flipped = loss.copy()
    flipped.loc["a", ["2025Q1", "2024Q4"]] = 100.0         # test quarter and the not-yet-published quarter
    for L in (loss, flipped):
        assert R.quarter_picks(L, ["a", "b"], ["2025Q1"], "travel_day") == {"2025Q1": "a"}
    late = loss.copy()
    late.loc["a", "2024Q4"] = 100.0                        # published before 2025Q2 is built: may change it
    assert R.quarter_picks(late, ["a", "b"], ["2025Q2"], "travel_day") == {"2025Q2": "b"}


def test_describe_picks_round_trip():
    R = _run_ml()
    picks = {"2023Q1": "lightgbm tweedie default params", "2023Q2": "random forest leaf=500 max_features=0.1",
             "2023Q3": "logistic C=10.0", "2023Q4": "logistic C=10.0"}
    names, by_quarter = R.describe_picks(picks)
    assert names == "lightgbm tweedie default params / random forest leaf=500 max_features=0.1 / logistic C=10.0"
    assert dict(kv.split("=", 1) for kv in by_quarter.split(";")) == picks
