#!/usr/bin/env python
"""Recompute real-flight booking queries and independently verify their inputs."""
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flight_delay.booking import build_booking_dataset
from flight_delay.dataset import empirical_probabilities, feature_columns
from flight_delay.features import HISTORY_METRICS, sqlstr


def validate(root):
    with duckdb.connect(str(root / "flight_delay.duckdb"), read_only=True) as con:
        con.execute("SET TimeZone='UTC'")
        con.execute("SET threads=4")
        con.execute("SET memory_limit='5GB'")
        cohort = con.execute("""SELECT flight_id, scheduled_departure_utc FROM flights
          WHERE flight_date=DATE '2025-07-15' AND timestamp_valid AND origin='ORD'
          ORDER BY flight_id LIMIT 3""").fetchdf()
        if len(cohort) != 3:
            raise RuntimeError("Smoke test requires the delivered July 2025 flight partition")
        requests = pd.DataFrame([
            {"query_id": f"{row.flight_id}_{hours}h", "flight_id": row.flight_id,
             "booking_time": (row.scheduled_departure_utc - pd.Timedelta(hours=hours)).isoformat()}
            for row in cohort.itertuples() for hours in [720, 168, 2]])
        dataset = build_booking_dataset(requests, include_weather=True, data_dir=root)
        f = dataset.features
        checks = {"query_rows": len(f), "unique_flights": f.flight_id.nunique(),
                  "history_comparisons": 0, "cached_snapshot_comparisons": 0,
                  "history_mismatches": 0, "cached_snapshot_mismatches": 0,
                  "weather_cutoff_violations": 0}
        for row in f.itertuples():
            for level, keys in {"flight": ["carrier", "flight_number", "origin", "destination"],
                                "route": ["origin", "destination"], "carrier": ["carrier"], "global": []}.items():
                where = " AND ".join(f"{key}={sqlstr(getattr(row, key))}" for key in keys)
                truth = con.execute(f"""SELECT count(*), count(delay_class), avg(is_cancelled),
                    avg((delay_class=0)::INT), avg((delay_class=1)::INT), avg((delay_class=2)::INT),
                    avg(arrival_delay_minutes) FILTER(WHERE delay_label_eligible)
                    FROM flights WHERE flight_date BETWEEN {sqlstr(row.history_window_start)}::DATE
                      AND {sqlstr(row.history_window_end)}::DATE {'AND '+where if where else ''}""").fetchone()
                for metric, value in zip(HISTORY_METRICS, truth):
                    stored = getattr(row, f"history_{level}_{metric}")
                    equal = pd.isna(stored) if value is None else np.isclose(stored, value, rtol=1e-6, atol=1e-7)
                    checks["history_comparisons"] += 1
                    checks["history_mismatches"] += int(not equal)
            for side in ["origin", "destination"]:
                obs = getattr(row, f"{side}_weather_observation_utc")
                if pd.notna(obs):
                    age = (row.prediction_cutoff_utc - obs).total_seconds() / 60
                    checks["weather_cutoff_violations"] += int(not 15 <= age <= 180)
        con.register("cohort", cohort)
        for hours, horizon in [(720, "booking"), (2, "travel_day")]:
            columns = feature_columns(horizon, root)
            cached = con.execute(f"SELECT f.* FROM {horizon}_features f JOIN cohort c USING(flight_id)").fetchdf().set_index("flight_id").sort_index()
            custom = f[f.lead_time_hours.eq(hours)].set_index("flight_id").sort_index()
            for column in columns:
                left, right = cached[column], custom[column]
                if pd.api.types.is_numeric_dtype(left.dtype) and not pd.api.types.is_bool_dtype(left.dtype):
                    equal = np.isclose(left.to_numpy(dtype=float, na_value=np.nan), right.to_numpy(dtype=float, na_value=np.nan),
                                       rtol=1e-6, atol=1e-7, equal_nan=True)
                else:
                    equal = (left.eq(right) | (left.isna() & right.isna())).fillna(False).to_numpy()
                checks["cached_snapshot_comparisons"] += len(equal)
                checks["cached_snapshot_mismatches"] += int((~equal).sum())
    X, y, metadata = dataset.for_task()
    probabilities = empirical_probabilities(X)
    assert len(X) == len(requests) == len(y) == len(metadata)
    assert probabilities.p_cancelled.between(0, 1).all()
    assert np.allclose(probabilities.filter(like="p_delay_").sum(axis=1), 1)
    assert not any(checks[k] for k in ["history_mismatches", "cached_snapshot_mismatches", "weather_cutoff_violations"]), checks
    output = dataset.save(root / "processed/booking_query_example")
    requests.to_csv(output / "requests.csv", index=False)
    preview = f[["query_id", "flight_id", "carrier", "flight_number", "origin", "destination",
                 "scheduled_departure_utc", "prediction_cutoff_utc", "lead_time_hours",
                 "history_window_start", "history_window_end", "history_flight_n_flights",
                 "history_route_cancel_rate", "origin_weather_observation_utc", "origin_temperature_c"]]
    preview.to_csv(output / "preview.csv", index=False)
    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), **checks,
              "lead_time_hours": [720, 168, 2], "model_feature_count": len(X.columns),
              "output_directory": str(output.relative_to(root)),
              "note": "Real-data input validation, not a model performance benchmark."}
    (root / "reports/booking_query_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    validate(ROOT / "data")
