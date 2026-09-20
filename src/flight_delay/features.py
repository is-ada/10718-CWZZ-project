"""Monthly, bounded-memory feature engineering with causal as-of joins."""
from __future__ import annotations

import hashlib
import json
import concurrent.futures as cf
from pathlib import Path

import duckdb
import pandas as pd

from .download import log
from .weather import WEATHER_FEATURES

SCHEDULE_FEATURES = ["carrier", "carrier_dot_id", "flight_number", "origin", "destination",
    "scheduled_departure_hhmm", "scheduled_arrival_hhmm", "scheduled_elapsed_minutes", "distance_miles",
    "year", "month_of_year", "day_of_week", "day_of_month", "departure_hour", "arrival_hour", "is_weekend",
    "origin_is_core", "destination_is_core"]
HISTORY_METRICS = ["n_flights", "n_completed", "cancel_rate", "delay_lt15_rate", "delay_15_59_rate", "delay_ge60_rate", "mean_arrival_delay_minutes"]
LEVELS = ["flight", "route", "carrier", "global"]
HISTORY_FEATURES = [f"history_{level}_{metric}" for level in LEVELS for metric in HISTORY_METRICS]
METADATA = ["flight_id", "flight_date", "split", "scheduled_departure_utc", "scheduled_arrival_utc", "prediction_cutoff_utc", "history_window_start", "history_window_end", "history_full_window_available", "timestamp_valid"]
LABEL_COLUMNS = ["flight_id", "flight_date", "split", "is_cancelled", "is_diverted", "arrival_delay_minutes", "delay_class", "delay_label_eligible"]


def sqlstr(value):
    return "'" + str(value).replace("'", "''") + "'"


def connect(path=":memory:"):
    con = duckdb.connect(str(path))
    con.execute("SET memory_limit='5GB'")
    con.execute("SET threads=4")
    con.execute("SET TimeZone='UTC'")
    con.execute("SET preserve_insertion_order=false")
    return con


def copy_parquet(con, query, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    con.execute(f"COPY ({query}) TO {sqlstr(temp)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    temp.replace(path)


def build_history(con, root, month_start, config):
    # Include every potentially usable history date, and no current target outcomes.
    earliest = month_start - pd.Timedelta(days=config["booking_horizon_days"] + config["history_reporting_lag_days"] + config["history_window_days"] + 3)
    latest = month_start + pd.offsets.MonthEnd(1) - pd.Timedelta(days=config["history_reporting_lag_days"])
    build_history_range(con, root, earliest, latest)


def build_history_range(con, root, earliest, latest):
    """Build daily cumulative statistics over an explicit inclusive date range."""
    paths = sorted((root / "interim/flights").glob("*.parquet"))
    if not paths:
        raise RuntimeError("No normalized flight data; run flight processing first")
    files = [str(p) for p in paths
             if pd.Timestamp(p.stem) <= latest and pd.Timestamp(p.stem) + pd.offsets.MonthEnd(1) >= earliest]
    empty = not files
    source = f"read_parquet({sqlstr(paths[0])})" if empty else f"read_parquet([{','.join(map(sqlstr, files))}])"
    # This stores cumulative *daily* counts, permitting exact 30-calendar-day windows
    # even when a route has no flights on some days (no forward-filled rolling rates).
    con.execute(f"""
      CREATE OR REPLACE TEMP TABLE history AS
      WITH daily AS (
        SELECT flight_date::DATE AS day,
          CASE WHEN grouping(carrier)=1 THEN 'global'
               WHEN grouping(origin)=1 THEN 'carrier'
               WHEN grouping(flight_number)=1 THEN 'route' ELSE 'flight' END AS level,
          CASE WHEN grouping(carrier)=1 THEN '*'
               WHEN grouping(origin)=1 THEN carrier
               WHEN grouping(flight_number)=1 THEN origin || '|' || destination
               ELSE carrier || '|' || flight_number || '|' || origin || '|' || destination END AS key,
          count(*) AS n, sum(is_cancelled) AS cancelled,
          count(delay_class) AS completed,
          count(*) FILTER(WHERE delay_class=0) AS d0,
          count(*) FILTER(WHERE delay_class=1) AS d1,
          count(*) FILTER(WHERE delay_class=2) AS d2,
          sum(CASE WHEN delay_label_eligible THEN arrival_delay_minutes ELSE 0 END) AS delay_sum
        FROM {source}
        WHERE {'FALSE AND' if empty else ''} flight_date >= {sqlstr(earliest.strftime('%Y-%m-%d'))}::DATE
          AND flight_date <= {sqlstr(latest.strftime('%Y-%m-%d'))}::DATE
        GROUP BY GROUPING SETS ((flight_date), (flight_date,carrier),
          (flight_date,origin,destination,carrier),
          (flight_date,carrier,flight_number,origin,destination))
      ), consolidated AS (
        SELECT day, level, key, sum(n) n, sum(cancelled) cancelled, sum(completed) completed,
               sum(d0) d0, sum(d1) d1, sum(d2) d2, sum(delay_sum) delay_sum
        FROM daily GROUP BY day, level, key
      )
      SELECT day, level, key, {', '.join(f'sum({c}) OVER w AS {c}' for c in ['n','cancelled','completed','d0','d1','d2','delay_sum'])}
      FROM consolidated WINDOW w AS (PARTITION BY level,key ORDER BY day ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
    """)


def history_features(con, config, horizon):
    cutoff = "booking_cutoff_utc" if horizon == "booking" else "prediction_cutoff_utc"
    lag, window = config["history_reporting_lag_days"], config["history_window_days"]
    con.execute(f"""CREATE OR REPLACE TEMP TABLE features AS
      SELECT flight_id, flight_date::DATE AS flight_date, split,
        scheduled_departure_utc, scheduled_arrival_utc, {cutoff} AS prediction_cutoff_utc,
        {cutoff}::DATE - {lag + window} AS history_window_start,
        {cutoff}::DATE - {lag + 1} AS history_window_end,
        ({cutoff}::DATE - {lag + window} >= DATE '{config['start_year']}-01-01') AS history_full_window_available,
        timestamp_valid, {', '.join(c for c in SCHEDULE_FEATURES if c not in ['year','month_of_year','day_of_week','day_of_month','departure_hour','arrival_hour','is_weekend'])},
        year(flight_date)::SMALLINT AS year,
        month(flight_date)::TINYINT AS month_of_year, isodow(flight_date)::TINYINT AS day_of_week,
        day(flight_date)::TINYINT AS day_of_month,
        (scheduled_departure_hhmm::INT // 100 % 24)::TINYINT AS departure_hour,
        (scheduled_arrival_hhmm::INT // 100 % 24)::TINYINT AS arrival_hour,
        isodow(flight_date) IN (6,7) AS is_weekend
      FROM target""")
    for level in LEVELS:
        key = {"flight": "f.carrier || '|' || f.flight_number || '|' || f.origin || '|' || f.destination",
               "route": "f.origin || '|' || f.destination", "carrier": "f.carrier", "global": "'*'"}[level]
        con.execute(f"CREATE OR REPLACE TEMP TABLE h AS SELECT * FROM history WHERE level='{level}'")
        delta = lambda c: f"(coalesce(u.{c},0)-coalesce(l.{c},0))"
        prefix = "history_" + level + "_"
        con.execute(f"""CREATE OR REPLACE TEMP TABLE next_features AS
          SELECT f.*,
            {delta('n')}::INTEGER AS {prefix}n_flights,
            {delta('completed')}::INTEGER AS {prefix}n_completed,
            ({delta('cancelled')} / nullif({delta('n')},0))::FLOAT AS {prefix}cancel_rate,
            ({delta('d0')} / nullif({delta('completed')},0))::FLOAT AS {prefix}delay_lt15_rate,
            ({delta('d1')} / nullif({delta('completed')},0))::FLOAT AS {prefix}delay_15_59_rate,
            ({delta('d2')} / nullif({delta('completed')},0))::FLOAT AS {prefix}delay_ge60_rate,
            ({delta('delay_sum')} / nullif({delta('completed')},0))::FLOAT AS {prefix}mean_arrival_delay_minutes
          FROM features f
          ASOF LEFT JOIN h u ON {key}=u.key AND f.history_window_end >= u.day
          ASOF LEFT JOIN h l ON {key}=l.key AND f.history_window_start > l.day
        """)
        con.execute("DROP TABLE features")
        con.execute("ALTER TABLE next_features RENAME TO features")


def load_weather_year(con, root, year):
    files = [str(p) for y in [year - 1, year] for p in (root / f"interim/weather/{y}").glob("*.parquet")]
    if not files:
        raise RuntimeError(f"No weather processed for {year}")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE weather AS
       SELECT * FROM read_parquet([{','.join(map(sqlstr,files))}])
       WHERE observation_utc >= TIMESTAMPTZ '{year-1}-12-30 00:00:00+00'
         AND observation_utc < TIMESTAMPTZ '{year+1}-01-01 00:00:00+00'
       QUALIFY row_number() OVER (PARTITION BY station_id, observation_utc ORDER BY report_type DESC, source DESC)=1
    """)


def join_weather(con, root, config):
    con.execute(f"CREATE OR REPLACE TEMP VIEW airport_map AS SELECT * FROM read_parquet({sqlstr(root / 'processed/airports.parquet')})")
    max_age = config["weather_max_age_hours"] * 60
    lag = config["weather_latency_minutes"]
    for side in ["origin", "destination"]:
        con.execute(f"""CREATE OR REPLACE TEMP TABLE with_map AS
          SELECT f.*, a.station_id AS {side}_station_id,
              f.prediction_cutoff_utc - INTERVAL '{lag} minutes' AS _weather_lookup_time
          FROM features f LEFT JOIN airport_map a ON f.{side}=a.airport""")
        valid = f"w.observation_utc >= f.prediction_cutoff_utc - INTERVAL '{max_age} minutes'"
        con.execute(f"""CREATE OR REPLACE TEMP TABLE next_features AS
          SELECT f.* EXCLUDE (_weather_lookup_time),
            CASE WHEN {valid} THEN w.observation_utc END AS {side}_weather_observation_utc,
            CASE WHEN {valid} THEN (epoch(f.prediction_cutoff_utc-w.observation_utc)/60)::FLOAT END AS {side}_weather_age_minutes,
            NOT coalesce({valid}, FALSE) AS {side}_weather_missing,
            {', '.join(f'CASE WHEN {valid} THEN w.{c} END AS {side}_{c}' for c in WEATHER_FEATURES)}
          FROM with_map f ASOF LEFT JOIN weather w
            ON f.{side}_station_id=w.station_id AND f._weather_lookup_time >= w.observation_utc""")
        con.execute("DROP TABLE features")
        con.execute("ALTER TABLE next_features RENAME TO features")


def build_features(root, config, year=None):
    for name in ["flights_quality.json", "weather_quality.json", "weather_errors.json"]:
        if not (root / "reports" / name).exists():
            raise RuntimeError(f"Run flight and weather processing to completion first: missing {name}")
    if json.loads((root / "reports/weather_errors.json").read_text()):
        raise RuntimeError("Weather downloads/processing have unresolved failures; rerun the weather stage")
    con = connect()
    source_paths = sorted((root / "interim").rglob("*.parquet")) + [root / "processed/airports.parquet"]
    upstream = [(str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns) for p in source_paths]
    signature = hashlib.sha256(Path(__file__).read_bytes() + json.dumps(config, sort_keys=True).encode()
                               + json.dumps(upstream).encode()).hexdigest()
    reports = []
    loaded_year = None
    for path in sorted((root / "interim/flights").glob("*.parquet")):
        month = pd.Timestamp(path.stem)
        if year is not None and month.year != year:
            continue
        label_out = root / f"processed/labels/{path.name}"
        booking_out = root / f"processed/booking/{path.name}"
        day_out = root / f"processed/travel_day/{path.name}"
        report_out = root / f"reports/partitions/{path.stem}.json"
        if report_out.exists() and all(p.exists() for p in [label_out, booking_out, day_out]):
            previous = json.loads(report_out.read_text())
            if previous.get("processing_signature") == signature:
                reports.append(previous)
                continue
        log(f"Features {path.stem}: building history")
        con.execute(f"CREATE OR REPLACE TEMP VIEW target AS SELECT * FROM read_parquet({sqlstr(path)})")
        copy_parquet(con, f"SELECT {','.join(LABEL_COLUMNS)} FROM target", label_out)
        build_history(con, root, month, config)
        history_features(con, config, "booking")
        copy_parquet(con, "SELECT * FROM features ORDER BY flight_id", booking_out)
        history_features(con, config, "travel_day")
        if loaded_year != month.year:
            log(f"Features: loading {month.year} weather")
            load_weather_year(con, root, month.year)
            loaded_year = month.year
        join_weather(con, root, config)
        copy_parquet(con, "SELECT * FROM features ORDER BY flight_id", day_out)
        report = con.execute("""SELECT count(*) AS "rows",
            count(*)-count(DISTINCT flight_id) duplicate_ids,
            count(*) FILTER(WHERE NOT timestamp_valid) invalid_timestamps,
            count(*) FILTER(WHERE NOT origin_weather_missing) origin_weather_matched,
            count(*) FILTER(WHERE NOT destination_weather_missing) destination_weather_matched,
            count(*) FILTER(WHERE origin_weather_observation_utc > prediction_cutoff_utc
              OR destination_weather_observation_utc > prediction_cutoff_utc) future_weather_violations,
            count(*) FILTER(WHERE history_window_end >= prediction_cutoff_utc::DATE) future_history_violations,
            count(*) FILTER(WHERE history_full_window_available) full_history_window_rows,
            count(*) FILTER(WHERE history_global_n_flights=0) no_history_rows
          FROM features""").fetchdf().iloc[0].to_dict()
        report = {k: int(v) for k,v in report.items()}
        report["month"] = path.stem
        report["processing_signature"] = signature
        if report["duplicate_ids"] or report["future_weather_violations"] or report["future_history_violations"]:
            raise RuntimeError(f"Feature quality invariant failed: {report}")
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(report, indent=2) + "\n")
        reports.append(report)
        log(f"Features {path.stem}: {report['rows']:,} rows, weather {report['origin_weather_matched']/report['rows']:.1%}/{report['destination_weather_matched']/report['rows']:.1%}")
    con.close()
    if year is not None:
        return reports
    (root / "reports/features_quality.json").write_text(json.dumps(reports, indent=2) + "\n")
    schema = {
        "metadata_columns": METADATA,
        "booking_features": SCHEDULE_FEATURES + HISTORY_FEATURES,
        "travel_day_features": SCHEDULE_FEATURES + HISTORY_FEATURES + [f"{s}_{c}" for s in ["origin", "destination"] for c in [*WEATHER_FEATURES, "weather_age_minutes", "weather_missing"]],
        "categorical_features": ["carrier", "flight_number", "origin", "destination"],
        "labels": {"cancellation": "is_cancelled", "delay": "delay_class", "delay_class_names": {"0": "less_than_15_minutes", "1": "15_to_59_minutes", "2": "60_minutes_or_more"}},
        "config": config,
    }
    (root / "processed/feature_schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    return reports


def _build_year(args):
    root, config, year = args
    return build_features(root, config, year=year)


def build_features_parallel(root, config, workers=2):
    """Independent years share immutable sources; each writer owns its months."""
    years = sorted({int(p.stem[:4]) for p in (root / "interim/flights").glob("*.parquet")})
    if workers > 1:
        with cf.ProcessPoolExecutor(max_workers=workers) as pool:
            for year, reports in zip(years, pool.map(_build_year, [(root,config,y) for y in years])):
                log(f"Feature year {year} complete: {sum(r['rows'] for r in reports):,} flights")
    # Reuse completed partitions and write the single coherent aggregate manifest.
    return build_features(root, config)


def create_database(root):
    con = connect(root / "flight_delay.duckdb")
    for name, directory in [("flights", "interim/flights"), ("labels", "processed/labels"), ("booking_features", "processed/booking"), ("travel_day_features", "processed/travel_day")]:
        con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet({sqlstr((root / directory / '*.parquet').resolve())})")
    con.execute(f"CREATE OR REPLACE VIEW airports AS SELECT * FROM read_parquet({sqlstr((root / 'processed/airports.parquet').resolve())})")
    con.execute(f"CREATE OR REPLACE VIEW weather AS SELECT * FROM read_parquet({sqlstr((root / 'interim/weather/*/*.parquet').resolve())})")
    for horizon in ["booking", "travel_day"]:
        con.execute(f"""CREATE OR REPLACE VIEW {horizon}_dataset AS
            SELECT f.*, l.is_cancelled, l.is_diverted, l.arrival_delay_minutes, l.delay_class, l.delay_label_eligible
            FROM {horizon}_features f JOIN labels l USING(flight_id)""")
    con.close()
