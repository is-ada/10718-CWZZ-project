"""Recompute features at caller-selected, timezone-aware booking timestamps.

These are retrospective as-of experiments with explicit publication-lag
assumptions, not a reconstruction of the publisher's historical data versions.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import DEFAULT_DATA, LLM_INSTRUCTIONS
from .features import (HISTORY_FEATURES, LABEL_COLUMNS, METADATA, SCHEDULE_FEATURES,
                       build_history_range, connect, history_features, join_weather, sqlstr)
from .weather import WEATHER_FEATURES


@dataclass
class BookingDataset:
    features: pd.DataFrame
    labels: pd.DataFrame
    schema: dict

    def for_task(self, task="cancellation", *, ready_only=True):
        """Return aligned (X, y, metadata), excluding outcomes and IDs from X."""
        if task not in ("cancellation", "delay"):
            raise ValueError("task must be cancellation or delay")
        truth = self.labels.set_index("query_id").loc[self.features.query_id].reset_index()
        keep = pd.Series(True, index=self.features.index)
        if ready_only:
            keep &= self.features.timestamp_valid & self.features.history_full_window_available
        if task == "delay":
            keep &= truth.delay_label_eligible
        target = "is_cancelled" if task == "cancellation" else "delay_class"
        return (self.features.loc[keep, self.schema["feature_columns"]].reset_index(drop=True),
                truth.loc[keep, target].astype("int8").reset_index(drop=True),
                self.features.loc[keep, self.schema["metadata_columns"]].reset_index(drop=True))

    def save(self, output_dir):
        """Write model inputs, separate labels, schema, and label-free LLM JSONL."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.features.to_parquet(output_dir / "features.parquet", compression="zstd", index=False)
        self.labels.to_parquet(output_dir / "labels.parquet", compression="zstd", index=False)
        (output_dir / "schema.json").write_text(json.dumps(self.schema, indent=2) + "\n")
        config = self.schema["config"]
        note = (f" History window: {config['history_window_days']} calendar days with an assumed "
                f"{config['history_reporting_lag_days']}-day BTS publication lag. "
                "Any weather describes the booking time, not the future flight's weather. "
                "Schedules and weather come from retrospective archives; historical publication "
                "versions are unavailable.")
        prompt_columns = ["flight_date", "prediction_cutoff_utc", "history_window_start",
                          "history_window_end", "history_full_window_available", *self.schema["feature_columns"]]
        inputs = json.loads(self.features[prompt_columns].to_json(orient="records", date_format="iso"))
        with (output_dir / "inputs.jsonl").open("w") as out:
            for row, facts in zip(self.features.itertuples(index=False), inputs):
                out.write(json.dumps({"query_id": row.query_id, "flight_id": row.flight_id,
                                      "horizon": "booking", "system": LLM_INSTRUCTIONS + note,
                                      "input": facts}, allow_nan=False) + "\n")
        return output_dir


def _utc_timestamp(value):
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid booking_time: {value!r}") from exc
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError("booking_time must include a timezone, e.g. 2025-06-01T12:00:00Z")
    return timestamp.tz_convert("UTC")


def _load_booking_weather(con, root, cutoffs, stations):
    """Load only the booking-time years/stations, including year boundaries."""
    first, last = cutoffs.min() - pd.Timedelta(hours=24), cutoffs.max()
    paths = [root / f"interim/weather/{year}/{station}.parquet"
             for year in range(first.year - 1, last.year + 2) for station in stations]
    paths = [p for p in paths if p.exists()]
    if not paths:
        # Preserve the real nullable boolean/numeric schema even with no coverage.
        example = next((root / "interim/weather").glob("*/*.parquet"), None)
        if example is None:
            raise RuntimeError("Weather requested but no weather data is processed")
        con.execute(f"CREATE OR REPLACE TEMP TABLE weather AS SELECT * FROM read_parquet({sqlstr(example)}) WHERE FALSE")
        return
    con.execute(f"""CREATE OR REPLACE TEMP TABLE weather AS
      SELECT * FROM read_parquet([{','.join(map(sqlstr, paths))}])
      WHERE observation_utc >= {sqlstr(first.isoformat())}::TIMESTAMPTZ
        AND observation_utc < {sqlstr(last.isoformat())}::TIMESTAMPTZ
      QUALIFY row_number() OVER (PARTITION BY station_id, observation_utc
        ORDER BY report_type DESC, source DESC)=1""")


def build_booking_dataset(requests, *, booking_time=None, lead_time_hours=None,
                          include_weather=False, history_window_days=None,
                          data_dir=DEFAULT_DATA):
    """Build one row per requested (flight_id, booking time).

    requests: DataFrame with flight_id and optionally booking_time and query_id.
    Supply exactly one of: per-row booking_time, scalar booking_time, or a positive
    lead_time_hours relative to each flight's scheduled departure. Timestamps must
    include a timezone and precede departure. Repeated flights are supported;
    repeated identical requests need distinct explicit query_id values.

    Uses the processed snapshot's lag configuration. history_window_days can
    select a longer/shorter past window. Optional weather is observed *at booking*,
    never at the future departure or arrival. No model is trained here.
    The returned batch is in memory; submit bounded batches for large experiments.
    """
    root = Path(data_dir)
    if not isinstance(requests, pd.DataFrame) or requests.empty or "flight_id" not in requests:
        raise ValueError("requests must be a nonempty DataFrame with flight_id")
    has_row_times = "booking_time" in requests
    if sum([has_row_times, booking_time is not None, lead_time_hours is not None]) != 1:
        raise ValueError("Choose exactly one: requests.booking_time, booking_time, or lead_time_hours")
    req = requests[[c for c in ["query_id", "flight_id", "booking_time"] if c in requests]].copy().reset_index(drop=True)
    if req.flight_id.isna().any() or not req.flight_id.map(lambda v: isinstance(v, str) and bool(v.strip())).all():
        raise ValueError("flight_id must contain nonempty strings")
    if has_row_times:
        req["booking_time"] = pd.to_datetime([_utc_timestamp(t) for t in req.booking_time], utc=True)
    elif booking_time is not None:
        req["booking_time"] = _utc_timestamp(booking_time)
    elif (isinstance(lead_time_hours, bool) or not isinstance(lead_time_hours, (int, float))
          or not np.isfinite(lead_time_hours) or lead_time_hours <= 0):
        raise ValueError("lead_time_hours must be a positive finite number")

    snapshot = json.loads((root / "processed/feature_schema.json").read_text())
    config = dict(snapshot["config"])
    if history_window_days is not None:
        if isinstance(history_window_days, bool) or not isinstance(history_window_days, int) or history_window_days <= 0:
            raise ValueError("history_window_days must be a positive integer")
        config["history_window_days"] = history_window_days
    if config["weather_latency_minutes"] <= 0 or not 0 < config["weather_max_age_hours"] <= 24:
        raise ValueError("Weather latency must be positive and maximum age in (0, 24] hours")
    if config["history_reporting_lag_days"] < 0:
        raise ValueError("Historical reporting lag cannot be negative")
    paths = sorted((root / "interim/flights").glob("*.parquet"))
    if not paths:
        raise RuntimeError("No normalized flight data; run flight processing first")

    con = connect()
    try:
        con.register("requested_ids", req[["flight_id"]].drop_duplicates())
        con.execute(f"""CREATE TEMP TABLE selected_flights AS
          SELECT f.* FROM read_parquet([{','.join(map(sqlstr, paths))}], union_by_name=true) f
          JOIN requested_ids r USING(flight_id)""")
        schedule = con.execute("SELECT flight_id, scheduled_departure_utc, timestamp_valid FROM selected_flights").fetchdf()
        missing = set(req.flight_id) - set(schedule.flight_id)
        if missing:
            raise ValueError(f"Unknown flight_id(s): {sorted(missing)[:5]}")
        if schedule.flight_id.duplicated().any():
            raise RuntimeError("Duplicate flight identities in normalized data")
        req = req.merge(schedule, on="flight_id", how="left", validate="many_to_one")
        if not req.timestamp_valid.fillna(False).all():
            raise ValueError("Requested flights include invalid/ambiguous scheduled timestamps")
        if lead_time_hours is not None:
            req["booking_time"] = req.scheduled_departure_utc - pd.Timedelta(hours=lead_time_hours)
        if not (req.booking_time < req.scheduled_departure_utc).all():
            raise ValueError("Every booking_time must be strictly before scheduled departure")
        if "query_id" not in req:
            req["query_id"] = [hashlib.sha256(f"{f}|{t.isoformat()}".encode()).hexdigest()[:24]
                               for f, t in zip(req.flight_id, req.booking_time)]
        if (req.query_id.isna().any() or req.query_id.duplicated().any()
                or not req.query_id.map(lambda v: isinstance(v, str) and bool(v.strip())).all()):
            raise ValueError("query_id must contain unique nonempty strings; deduplicate identical requests or name them explicitly")
        req["_request_order"] = np.arange(len(req))
        cutoffs = req[["flight_id", "booking_time"]].drop_duplicates()
        outputs = []
        # Batch by query month, never by the future flight's month/year.
        for _, block in cutoffs.groupby(cutoffs.booking_time.dt.strftime("%Y-%m"), sort=True):
            con.register("query_block", block)
            con.execute("""CREATE OR REPLACE TEMP TABLE target AS
              SELECT f.* EXCLUDE(booking_cutoff_utc), q.booking_time AS booking_cutoff_utc
              FROM selected_flights f JOIN query_block q USING(flight_id)""")
            lag, window = config["history_reporting_lag_days"], config["history_window_days"]
            earliest = block.booking_time.min().tz_localize(None).normalize() - pd.Timedelta(days=lag + window)
            latest = block.booking_time.max().tz_localize(None).normalize() - pd.Timedelta(days=lag + 1)
            expected = pd.period_range(max(earliest, pd.Timestamp(f"{config['start_year']}-01-01")), latest, freq="M")
            absent = [str(month) for month in expected if not (root / f"interim/flights/{month}.parquet").exists()]
            if absent:
                raise RuntimeError(f"Missing historical flight partitions: {absent}")
            build_history_range(con, root, earliest, latest)
            history_features(con, config, "booking")
            if include_weather:
                mapping = pd.read_parquet(root / "processed/airports.parquet", columns=["airport", "station_id"])
                endpoints = con.execute("SELECT origin AS airport FROM target UNION SELECT destination FROM target").fetchdf().airport
                stations = mapping.loc[mapping.airport.isin(endpoints), "station_id"].dropna().unique()
                _load_booking_weather(con, root, block.booking_time, stations)
                join_weather(con, root, config)
            outputs.append(con.execute("SELECT * FROM features").fetchdf())

        frames = pd.concat(outputs, ignore_index=True)
        feature_rows = req[["query_id", "flight_id", "booking_time", "_request_order"]].merge(
            frames, left_on=["flight_id", "booking_time"], right_on=["flight_id", "prediction_cutoff_utc"],
            how="left", validate="many_to_one").sort_values("_request_order").reset_index(drop=True)
        feature_rows = feature_rows.drop(columns=["booking_time", "_request_order"])
        feature_rows["lead_time_hours"] = (feature_rows.scheduled_departure_utc - feature_rows.prediction_cutoff_utc).dt.total_seconds() / 3600
        con.register("ordered_requests", req[["query_id", "flight_id", "_request_order"]])
        labels = con.execute(f"""SELECT r.query_id, {','.join('f.'+c for c in LABEL_COLUMNS)}
          FROM ordered_requests r JOIN selected_flights f USING(flight_id) ORDER BY r._request_order""").fetchdf()
    finally:
        con.close()

    # Keep exported schemas identical for CSV StringDtype and Python object inputs.
    for frame in (feature_rows, labels):
        frame[["query_id", "flight_id"]] = frame[["query_id", "flight_id"]].astype("string")
    feature_columns = [*SCHEDULE_FEATURES, *HISTORY_FEATURES, "lead_time_hours"]
    if include_weather:
        feature_columns += [f"{s}_{c}" for s in ["origin", "destination"]
                            for c in [*WEATHER_FEATURES, "weather_age_minutes", "weather_missing"]]
    metadata_columns = ["query_id", *METADATA]
    if include_weather:
        metadata_columns += [f"{s}_{c}" for s in ["origin", "destination"]
                             for c in ["station_id", "weather_observation_utc"]]
    summary_path = root / "reports/summary.json"
    schema = {"format_version": 1, "horizon": "booking", "query_count": len(req),
              "generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "source_snapshot_generated_at_utc": json.loads(summary_path.read_text()).get("generated_at_utc") if summary_path.exists() else None,
              "feature_columns": feature_columns, "metadata_columns": metadata_columns,
              "feature_table_types": {c: str(dtype) for c, dtype in feature_rows.dtypes.items()},
              "label_table_types": {c: str(dtype) for c, dtype in labels.dtypes.items()},
              "categorical_features": snapshot.get("categorical_features", ["carrier", "flight_number", "origin", "destination"]),
              "labels": snapshot.get("labels", {}), "include_weather": include_weather,
              "config": config,
              "timing_policy": "Per-request booking time replaces the cached booking_horizon_days; histories and optional weather are recomputed.",
              "availability_limitations": "Assumed BTS publication lag and NOAA observation latency; retrospective schedules and revised weather archives have no historical publication-version guarantee."}
    return BookingDataset(feature_rows, labels, schema)
