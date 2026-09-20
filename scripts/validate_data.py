#!/usr/bin/env python
"""Full-dataset invariants and compact, inspectable quality summaries."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flight_delay.features import connect, sqlstr
from flight_delay.dataset import load_dataset, empirical_probabilities, export_llm_sample
from flight_delay.features import HISTORY_FEATURES


def check_history_against_source(con):
    """Recompute individual history windows directly, independently of as-of sums."""
    failures = 0
    for horizon in ["booking", "travel_day"]:
        columns = ["flight_id", "carrier", "flight_number", "origin", "destination", "history_window_start", "history_window_end", *HISTORY_FEATURES]
        samples = con.execute(f"SELECT {','.join(columns)} FROM {horizon}_features WHERE timestamp_valid AND history_full_window_available ORDER BY hash(flight_id,718) LIMIT 6").fetchdf()
        for row in samples.itertuples():
            for level, keys in {"flight":["carrier","flight_number","origin","destination"], "route":["origin","destination"], "carrier":["carrier"], "global":[]}.items():
                where = " AND ".join(f"{k}={sqlstr(getattr(row,k))}" for k in keys)
                actual = con.execute(f"""SELECT count(*)::INT, count(delay_class)::INT,
                    avg(is_cancelled), avg((delay_class=0)::INT), avg((delay_class=1)::INT), avg((delay_class=2)::INT),
                    avg(arrival_delay_minutes) FILTER(WHERE delay_label_eligible)
                    FROM flights WHERE flight_date >= {sqlstr(row.history_window_start)}::DATE
                    AND flight_date <= {sqlstr(row.history_window_end)}::DATE {'AND '+where if where else ''}""").fetchone()
                metrics = ["n_flights","n_completed","cancel_rate","delay_lt15_rate","delay_15_59_rate","delay_ge60_rate","mean_arrival_delay_minutes"]
                for metric, truth in zip(metrics, actual):
                    stored = getattr(row,f"history_{level}_{metric}")
                    if truth is None:
                        failures += int(not pd.isna(stored))
                    else:
                        failures += int(not np.isclose(stored, truth, rtol=1e-6, atol=1e-7))
    return failures


def validate(root, verify_downloads=False):
    con = connect(root / "flight_delay.duckdb")
    config = json.loads((ROOT / "config/data.json").read_text())
    by_split = con.execute("""SELECT split, count(*) flights, min(flight_date) first_date, max(flight_date) last_date,
        sum(is_cancelled) cancelled, sum(is_diverted) diverted,
        sum(delay_label_eligible::INT) delay_label_eligible,
        count(*) FILTER(WHERE delay_class=0) delay_lt15,
        count(*) FILTER(WHERE delay_class=1) delay_15_59,
        count(*) FILTER(WHERE delay_class=2) delay_ge60
        FROM labels GROUP BY split ORDER BY first_date""").fetchdf()
    checks = {}
    checks["invalid_labels"] = con.execute("""SELECT count(*) FROM labels WHERE
        is_cancelled NOT IN (0,1) OR is_diverted NOT IN (0,1)
        OR ((is_cancelled=1 OR is_diverted=1) AND delay_class IS NOT NULL)
        OR (delay_class=0 AND arrival_delay_minutes>=15)
        OR (delay_class=1 AND NOT (arrival_delay_minutes>=15 AND arrival_delay_minutes<60))
        OR (delay_class=2 AND arrival_delay_minutes<60)
        OR (delay_label_eligible AND delay_class IS NULL)""").fetchone()[0]
    checks["duplicate_flight_ids"] = con.execute("SELECT count(*)-count(DISTINCT flight_id) FROM labels").fetchone()[0]
    checks["partition_date_mismatches"] = con.execute(f"""SELECT count(*) FROM
        read_parquet({sqlstr(root / 'interim/flights/*.parquet')},filename=true)
        WHERE strftime(flight_date,'%Y-%m') != regexp_extract(filename,'([0-9]{{4}}-[0-9]{{2}})[.]parquet$',1)""").fetchone()[0]
    for horizon in ["booking", "travel_day"]:
        checks[f"{horizon}_duplicate_ids"] = con.execute(f"SELECT count(*)-count(DISTINCT flight_id) FROM {horizon}_features").fetchone()[0]
        checks[f"{horizon}_unmatched_labels"] = con.execute(f"""SELECT count(*) FROM
            (SELECT flight_id FROM {horizon}_features EXCEPT SELECT flight_id FROM labels)
            UNION ALL SELECT count(*) FROM (SELECT flight_id FROM labels EXCEPT SELECT flight_id FROM {horizon}_features)""").fetchdf().sum().iloc[0].item()
        checks[f"{horizon}_negative_history_counts"] = con.execute(f"""SELECT count(*) FROM {horizon}_features
          WHERE history_flight_n_flights<0 OR history_route_n_flights<0 OR history_carrier_n_flights<0 OR history_global_n_flights<0""").fetchone()[0]
    checks["weather_after_cutoff"] = con.execute(f"""SELECT count(*) FROM travel_day_features WHERE
         origin_weather_observation_utc > prediction_cutoff_utc - INTERVAL '{config['weather_latency_minutes']} minutes'
         OR destination_weather_observation_utc > prediction_cutoff_utc - INTERVAL '{config['weather_latency_minutes']} minutes'""").fetchone()[0]
    checks["history_recomputation_mismatches"] = check_history_against_source(con)
    coverage = con.execute("""SELECT strftime(flight_date,'%Y-%m') AS "month", count(*) flights,
        sum(timestamp_valid::INT) valid_timestamp,
        sum((NOT origin_weather_missing)::INT) origin_weather_matched,
        sum((NOT destination_weather_missing)::INT) destination_weather_matched,
        sum((NOT origin_weather_missing AND NOT destination_weather_missing)::INT) both_weather_matched,
        sum(history_full_window_available::INT) full_history_window
        FROM travel_day_features GROUP BY 1 ORDER BY 1""").fetchdf()
    airport_coverage = con.execute("""SELECT airport, count(*) endpoints, avg(missing::INT) weather_missing_fraction
        FROM (SELECT origin airport, origin_weather_missing missing FROM travel_day_features
              UNION ALL SELECT destination, destination_weather_missing FROM travel_day_features)
        GROUP BY airport ORDER BY endpoints DESC""").fetchdf()
    important_weather = ["temperature_c", "wind_speed_mps", "wind_gust_mps", "visibility_km", "precipitation_mm", "station_pressure_hpa"]
    missingness = con.execute(f"""SELECT year(flight_date) AS year, count(*) AS flights,
        {','.join(f'avg(({s}_{c} IS NULL)::INT) AS {s}_{c}_missing_fraction' for s in ['origin','destination'] for c in important_weather)}
        FROM travel_day_features GROUP BY 1 ORDER BY 1""").fetchdf()
    weather_quality = json.loads((root / "reports/weather_quality.json").read_text())
    timestamp_corrections = [{"station_id": j["station_id"], "year": j["year"],
                              "expected_offset_hours": j["expected_standard_utc_offset_hours"],
                              "inferred_offset_hours": j["inferred_lcd_utc_offset_hours"],
                              "metar_comparisons": j["utc_metar_checked"], "differing_lcd_times": j["utc_metar_mismatches"]}
                             for j in weather_quality if j.get("status")=="processed" and j.get("utc_metar_mismatches",0)]
    files = list((root / "raw").rglob("*.json"))
    hash_failures = []
    if verify_downloads:
        for p in files:
            info = json.loads(p.read_text())
            if "sha256" not in info:
                continue
            source = p.with_suffix("")
            h = hashlib.sha256()
            with source.open("rb") as f:
                while chunk := f.read(8 * 1024 * 1024):
                    h.update(chunk)
            if h.hexdigest() != info["sha256"]:
                hash_failures.append(str(source))
        checks["download_checksum_failures"] = len(hash_failures)
    if any(checks.values()):
        raise AssertionError(f"Data invariants failed: {checks}")
    count = int(by_split.flights.sum())
    totals = {c: int(coverage[c].sum()) for c in coverage.columns if c != "month"}
    summary = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "config": config,
               "flight_rows": count, "flight_months": len(coverage), "airport_count": len(airport_coverage),
               "weather_station_count": len({j['station_id'] for j in weather_quality}),
               "weather_station_years_requested": len(weather_quality),
               "weather_station_years_available": sum(j.get('status')=='processed' for j in weather_quality),
               "weather_station_years_unavailable": sum(j.get('status')=='not_available' for j in weather_quality),
               "weather_station_years_with_hourly_observations": sum(j.get('hourly_rows',0)>0 for j in weather_quality),
               "weather_observation_rows": sum(j.get('hourly_rows',0) for j in weather_quality),
               "by_split": json.loads(by_split.to_json(orient="records", date_format="iso")),
               "feature_totals": totals, "invariant_failures": checks,
               "source_files_with_manifests": sum("sha256" in json.loads(p.read_text()) for p in files),
               "download_checksums_verified": verify_downloads,
               "raw_bytes": sum(p.stat().st_size for p in (root / "raw").rglob("*") if p.is_file()),
               "processed_bytes": sum(p.stat().st_size for directory in ["interim", "processed"] for p in (root / directory).rglob("*") if p.is_file())}
    coverage.to_csv(root / "reports/monthly_coverage.csv", index=False)
    airport_coverage.to_csv(root / "reports/airport_coverage.csv", index=False)
    missingness.to_csv(root / "reports/feature_missingness_by_year.csv", index=False)
    pd.DataFrame(timestamp_corrections).to_csv(root / "reports/weather_timestamp_corrections.csv", index=False)
    by_split.to_csv(root / "reports/split_summary.csv", index=False)
    (root / "reports/summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    schema = json.loads((root / "processed/feature_schema.json").read_text())
    (root / "reports/feature_schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    dictionary = []
    for view in ["flights", "labels", "booking_features", "travel_day_features", "weather", "airports"]:
        for col in con.execute(f"DESCRIBE {view}").fetchdf().itertuples():
            dictionary.append({"table": view, "column": col.column_name, "type": col.column_type,
                               "model_input": col.column_name in schema.get(view.replace("_features", "") + "_features", [])})
    pd.DataFrame(dictionary).to_csv(root / "reports/data_dictionary.csv", index=False)
    con.close()
    # Exercise the user-facing loader and non-ML interfaces on real holdout records.
    X, y, metadata = load_dataset(data_dir=root, split="test", limit=1000)
    probabilities = empirical_probabilities(X)
    score = float(((probabilities.p_cancelled - y)**2).mean())
    summary["non_ml_smoke_sample_rows"] = len(y)
    summary["non_ml_smoke_cancellation_brier"] = score
    (root / "reports/summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for horizon in ["booking", "travel_day"]:
        for split in ["validation", "test", "recent_test"]:
            export_llm_sample(horizon, split, data_dir=root)
    preview = pd.concat([metadata, X, probabilities], axis=1).head(200)
    preview.to_csv(root / "processed/example_travel_day.csv", index=False)
    summary["processed_bytes"] = sum(p.stat().st_size for directory in ["interim", "processed"] for p in (root / directory).rglob("*") if p.is_file())
    (root / "reports/summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-downloads", action="store_true", help="Recompute every raw source SHA-256")
    args = parser.parse_args()
    validate(ROOT / "data", args.verify_downloads)
