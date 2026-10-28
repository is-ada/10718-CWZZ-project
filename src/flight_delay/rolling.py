"""Rolling-origin (quarterly) folds and the data loader shared by baselines and ML models.

A fold is one calendar quarter Q of *flight dates*. The model that serves Q is
built at the start of Q's prediction period from labels that are already
published (assumed 90-day BTS lag):

    available labels  : flight_date <  start(Q) - lag        (lag 90 d travel day,
                                                              120 d booking = 30-d lead + 90)
    calibration window: the last 91 days of that labeled range (early stopping and
                        the travel-day warning threshold; never used for fitting)
    fit window        : the `train_years` before the calibration window

Model selection uses the 2024 quarters; 2025 quarters are the test folds (the
baselines' test year) and 2026 Q1-Q2 a later test. 2022-2023 quarters are extra
backtests of the frozen final configuration.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .dataset import DEFAULT_DATA, feature_columns
from .evaluation import LABEL_COLUMNS, add_outcome
from .ml_features import extra_columns, extra_dir

LAG_DAYS = {"travel_day": 90, "booking": 120}
CALIBRATION_DAYS = 91
VALIDATION_QUARTERS = [f"2024Q{i}" for i in range(1, 5)]
TEST_QUARTERS = [f"2025Q{i}" for i in range(1, 5)]
RECENT_QUARTERS = ["2026Q1", "2026Q2"]
BACKTEST_QUARTERS = [f"{y}Q{i}" for y in (2022, 2023) for i in range(1, 5)]


@dataclass(frozen=True)
class Fold:
    quarter: str
    horizon: str
    train_years: float = 3.0

    @property
    def test_start(self):
        return pd.Period(self.quarter, "Q").start_time.normalize()

    @property
    def test_end(self):  # exclusive
        return (pd.Period(self.quarter, "Q") + 1).start_time.normalize()

    @property
    def labels_end(self):  # exclusive: last labeled flight date is the day before
        return self.test_start - pd.Timedelta(days=LAG_DAYS[self.horizon])

    @property
    def calibration_start(self):
        return self.labels_end - pd.Timedelta(days=CALIBRATION_DAYS)

    @property
    def fit_start(self):
        return max(self.calibration_start - pd.Timedelta(days=round(365.25 * self.train_years)), pd.Timestamp("2016-01-01"))

    @property
    def last_year_quarter(self):  # (start, end) of the same calendar quarter one year earlier
        q = pd.Period(self.quarter, "Q") - 4
        return q.start_time.normalize(), (q + 1).start_time.normalize()

    @property
    def last_labeled_year(self):  # (start, end) of the 365 labeled days before labels_end
        return self.labels_end - pd.Timedelta(days=365), self.labels_end

    def describe(self):
        f = lambda t: f"{t:%Y-%m-%d}"
        return {"quarter": self.quarter, "fit": f"{f(self.fit_start)}..{f(self.calibration_start - pd.Timedelta(days=1))}",
                "calibration": f"{f(self.calibration_start)}..{f(self.labels_end - pd.Timedelta(days=1))}",
                "test": f"{f(self.test_start)}..{f(self.test_end - pd.Timedelta(days=1))}"}


def _files(data_dir, folder, start, end):
    months = pd.period_range(start, end - pd.Timedelta(days=1), freq="M")
    base = extra_dir(data_dir) if folder == "ml_extra" else Path(data_dir) / "processed" / folder
    paths = [base / f"{m}.parquet" for m in months]
    missing = [p.name for p in paths if not p.exists()]
    if missing:  # a silently missing month would drop rows from the joins
        raise FileNotFoundError(f"{base}: missing {', '.join(missing)}")
    return "[" + ",".join(f"'{p}'" for p in paths) + "]"


FIT_SEED = 718


def load_frame(horizon, start, end, *, sample=None, seed=FIT_SEED, exclude=None, data_dir=DEFAULT_DATA, extra=True,
               memory_limit="12GB"):
    """Features (+ engineered extras) and labels for flight dates in [start, end).

    Same readiness filter as the baselines (valid timestamp, full history window).
    ``sample`` keeps a deterministic hashed fraction of flights (seeded by ``seed``).
    ``exclude`` drops the training sample of that fraction (the flights a fold's models were fit
    on), so thresholds can be set on flights the models never saw.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    columns = feature_columns(horizon, data_dir)
    sampling = f"AND hash(f.flight_id, {int(seed)}) % 1000000 < {int(sample * 1_000_000)}" if sample and sample < 1 else ""
    if exclude:
        sampling += f" AND hash(f.flight_id, {FIT_SEED}) % 1000000 >= {int(min(exclude, 1) * 1_000_000)}"
    folder = "booking" if horizon == "booking" else "travel_day"
    extra_select, extra_join = "", ""
    if extra:
        names = extra_columns(horizon)
        extra_select = ", " + ", ".join(f"e.{c}" for c in names)
        extra_join = f"JOIN read_parquet({_files(data_dir, 'ml_extra', start, end)}) e USING (flight_id)"
    query = f"""SELECT f.flight_id, f.flight_date, {', '.join('f.' + c for c in columns)},
                {', '.join('l.' + c for c in LABEL_COLUMNS)} {extra_select}
                FROM read_parquet({_files(data_dir, folder, start, end)}) f
                JOIN read_parquet({_files(data_dir, 'labels', start, end)}) l USING (flight_id) {extra_join}
                WHERE f.flight_date >= ? AND f.flight_date < ? AND f.timestamp_valid
                  AND f.history_full_window_available {sampling}"""
    with duckdb.connect() as con:
        con.execute(f"SET memory_limit='{memory_limit}'")
        df = con.execute(query, [start, end]).fetchdf()
    df = df.sort_values("flight_id", kind="mergesort").reset_index(drop=True)
    return add_outcome(df)


def fold_frames(fold, *, fit_sample=None, data_dir=DEFAULT_DATA, test=True):
    """(fit, calibration, test) frames of one fold."""
    fit = load_frame(fold.horizon, fold.fit_start, fold.calibration_start, sample=fit_sample, data_dir=data_dir)
    calibration = load_frame(fold.horizon, fold.calibration_start, fold.labels_end, data_dir=data_dir)
    evaluated = load_frame(fold.horizon, fold.test_start, fold.test_end, data_dir=data_dir) if test else None
    return fit, calibration, evaluated


def sample_fraction(fold, rows, approx_rows_per_year=6_400_000):
    """Hash fraction that gives about ``rows`` fit rows for this fold's window."""
    years = (fold.calibration_start - fold.fit_start).days / 365.25
    return min(1.0, rows / (approx_rows_per_year * years))
