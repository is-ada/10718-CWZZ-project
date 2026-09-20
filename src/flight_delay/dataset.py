"""Small, explicit interfaces shared by statistical, tree, and LLM baselines."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data"


def feature_columns(horizon="travel_day", data_dir=DEFAULT_DATA):
    if horizon not in ["booking", "travel_day"]:
        raise ValueError("horizon must be booking or travel_day")
    return json.loads((Path(data_dir) / "processed/feature_schema.json").read_text())[horizon + "_features"]


def _query(horizon, split, task, data_dir, limit, seed, ready_only):
    if split not in ["train", "validation", "test", "recent_test"]:
        raise ValueError("Unknown chronological split")
    if task not in ["cancellation", "delay"]:
        raise ValueError("task must be cancellation or delay")
    columns = feature_columns(horizon, data_dir)
    target = "is_cancelled" if task == "cancellation" else "delay_class"
    where = f"f.split='{split}'"
    if task == "delay":
        where += " AND l.delay_label_eligible"
    if ready_only:
        where += " AND f.timestamp_valid AND f.history_full_window_available"
    suffix = ""
    if limit is not None:
        if not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        suffix = f" ORDER BY hash(f.flight_id, {int(seed)}) LIMIT {limit}"
    query = f"""SELECT f.flight_id, f.flight_date, f.prediction_cutoff_utc,
         {','.join('f.'+c for c in columns)}, l.{target} AS target
         FROM {horizon}_features f JOIN labels l USING(flight_id) WHERE {where}{suffix}"""
    return query, columns


def load_dataset(horizon="travel_day", split="train", task="cancellation", *, data_dir=DEFAULT_DATA,
                 limit=None, seed=718, ready_only=True):
    """Return (X, y, metadata). For full training use iter_batches to bound RAM.

    Numeric missing values remain missing. Fit imputers/encoders on train only.
    All cutoffs, IDs, outcomes, and actual-operation columns are excluded from X.
    """
    query, columns = _query(horizon, split, task, data_dir, limit, seed, ready_only)
    with duckdb.connect(str(Path(data_dir) / "flight_delay.duckdb"), read_only=True) as con:
        df = con.execute(query).fetchdf()
    return df[columns], df.target.astype("int8"), df[["flight_id", "flight_date", "prediction_cutoff_utc"]]


def iter_batches(horizon="travel_day", split="train", task="cancellation", *, data_dir=DEFAULT_DATA,
                 batch_size=100_000, ready_only=True):
    query, columns = _query(horizon, split, task, data_dir, None, 718, ready_only)
    with duckdb.connect(str(Path(data_dir) / "flight_delay.duckdb"), read_only=True) as con:
        reader = con.execute(query).to_arrow_reader(batch_size)
        for batch in reader:
            df = batch.to_pandas()
            yield df[columns], df.target.astype("int8"), df[["flight_id", "flight_date", "prediction_cutoff_utc"]]


def empirical_probabilities(X, min_flight_history=20, min_route_history=100, smoothing=20):
    """Non-ML baseline: historical frequency with fixed backoff and smoothing.

    No learned parameters. Historical inputs have already been cut off in time.
    Global no-history defaults (2% cancellation; .8/.15/.05 delay) are explicit
    fallback constants, not statistics estimated on validation/test labels.
    """
    result = pd.DataFrame(index=X.index)
    specifications = [
        ("p_cancelled", "cancel_rate", "n_flights", .02),
        ("p_delay_lt15", "delay_lt15_rate", "n_completed", .8),
        ("p_delay_15_59", "delay_15_59_rate", "n_completed", .15),
        ("p_delay_ge60", "delay_ge60_rate", "n_completed", .05),
    ]
    for output, metric, count, fallback in specifications:
        prior = X[f"history_global_{metric}"].fillna(fallback)
        estimate = prior.copy()
        for level, minimum in [("carrier", min_route_history), ("route", min_route_history), ("flight", min_flight_history)]:
            n = X[f"history_{level}_{count}"]
            p = X[f"history_{level}_{metric}"]
            smooth = (n * p + smoothing * prior) / (n + smoothing)
            estimate = estimate.where(~(n.ge(minimum) & p.notna()), smooth)
        result[output] = estimate.clip(0, 1)
    delay_cols = ["p_delay_lt15", "p_delay_15_59", "p_delay_ge60"]
    result[delay_cols] = result[delay_cols].div(result[delay_cols].sum(axis=1), axis=0)
    return result


def weather_checklist(X):
    """Observed-weather heuristics, NOT official warning/status reconstruction."""
    result = pd.DataFrame(index=X.index)
    for side in ["origin", "destination"]:
        if f"{side}_weather_missing" not in X:
            raise ValueError("Weather checklist requires travel_day features")
        result[side + "_weather_unknown"] = X[f"{side}_weather_missing"]
        result[side + "_adverse_weather"] = (
            X[f"{side}_wind_speed_mps"].ge(12) | X[f"{side}_wind_gust_mps"].ge(18)
            | X[f"{side}_visibility_km"].lt(1.6) | X[f"{side}_ceiling_m"].lt(300)
            | X[f"{side}_thunderstorm"].fillna(False) | X[f"{side}_freezing_precipitation"].fillna(False)
        )
    return result


LLM_INSTRUCTIONS = """Estimate flight disruption probabilities using only the supplied pre-flight information.
Return JSON with p_cancelled, p_delay_lt15, p_delay_15_59, p_delay_ge60.
Every value must be between 0 and 1. The three delay probabilities must sum to 1
and are conditional on a non-cancelled, non-diverted flight with an observed arrival.
Delay bins are arrival delay <15 minutes (includes early), 15-59 minutes, and >=60 minutes.
Weather units are Celsius, m/s, km, mm, hPa, and ceiling meters. Null means unknown.
Weather describes observations available before the prediction cutoff, not an arrival forecast.
Historical frequencies use the configured lagged calendar window; its dates and assumptions are supplied below.
Do not look up or recall the actual outcome of this flight."""


def export_llm_sample(horizon="travel_day", split="test", n=500, *, data_dir=DEFAULT_DATA, seed=718):
    """Shared uniformly hashed cohort; outcomes saved separately, never in prompts."""
    data_dir = Path(data_dir)
    X, y, meta = load_dataset(horizon, split, "cancellation", data_dir=data_dir, limit=n, seed=seed)
    output = data_dir / "processed/llm" / f"{horizon}_{split}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    clean = json.loads(X.to_json(orient="records"))
    config = json.loads((data_dir / "processed/feature_schema.json").read_text())["config"]
    history_note = f" History window: {config['history_window_days']} days, excluding the most recent {config['history_reporting_lag_days']} days before the UTC query date."
    with output.open("w") as f:
        for (_, m), inputs in zip(meta.iterrows(), clean):
            record = {"flight_id": m.flight_id, "horizon": horizon, "system": LLM_INSTRUCTIONS + history_note,
                      "input": {"flight_date": str(m.flight_date.date()), "prediction_cutoff_utc": str(m.prediction_cutoff_utc), **inputs}}
            f.write(json.dumps(record, allow_nan=False) + "\n")
    cohort = pd.DataFrame({"flight_id": meta.flight_id})
    with duckdb.connect(str(data_dir / "flight_delay.duckdb"), read_only=True) as con:
        con.register("cohort", cohort)
        truth = con.execute("SELECT l.* FROM labels l JOIN cohort c USING(flight_id)").fetchdf()
    truth.to_parquet(output.with_name(output.stem + "_labels.parquet"), index=False)
    return output
