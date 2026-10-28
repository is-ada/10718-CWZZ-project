"""Engineered features for the ML models, all computable at prediction time.

Built once from the released feature and label tables (``scripts/build_ml_features.py``)
and stored as compact monthly Parquet keyed by ``flight_id``:

* Longer history (labels with the same 90-day publication lag as the released
  30-day features): 365-day windows and a same-season-last-year window
  (calendar date - 365 +- 15 days) at several levels. Window ends are
  ``flight_date - 91`` for the travel day and ``flight_date - 121`` for booking
  (30-day lead + 90-day lag). Because the travel-day cutoff's UTC date is never
  earlier than the local flight date, these ends are never later than the
  released features' ``history_window_end``.
* Same-day scheduled congestion: counts from the published schedule only (no
  outcomes): departures at the origin in that hour, arrivals at the destination in
  that hour, the route's frequency and this flight's position in it, the airline's
  schedule at the origin. Counts cover in-scope flights (those touching a core hub).
* Holiday proximity (signed days to the nearest major US travel holiday).
* Travel day only: network weather stress, the number of core airports reporting an
  adverse condition at cutoffs in the previous UTC hour (observations older than
  this flight's own cutoff).
"""
from __future__ import annotations

import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .dataset import DEFAULT_DATA

TRAVEL_LAG, BOOKING_LAG = 91, 121


def extra_dir(data_dir=DEFAULT_DATA):
    """Where the monthly ml_extra Parquet lives: $CWZZ_ML_EXTRA, else data/processed/ml_extra
    (the override keeps the 6.5 GB of derived files out of a cloud-synced checkout)."""
    return Path(os.environ.get("CWZZ_ML_EXTRA") or Path(data_dir) / "processed" / "ml_extra")

HISTORY_LEVELS = {  # key expressions; {a} is a table alias prefix
    "flight": "{a}carrier || '|' || {a}flight_number || '|' || {a}origin || '|' || {a}destination",
    "route": "{a}origin || '|' || {a}destination",
    "carrier": "{a}carrier",
    "origin": "{a}origin",
    "dest": "{a}destination",
    "carrier_origin": "{a}carrier || '|' || {a}origin",
    "origin_hour": "{a}origin || '|' || {a}departure_hour::VARCHAR",
    "dest_hour": "{a}destination || '|' || {a}arrival_hour::VARCHAR",
}
SEASONAL_LEVELS = ["flight", "route", "origin", "dest"]
CONGESTION = ["sched_dep_origin_hour", "sched_arr_dest_hour", "sched_dep_origin_day", "sched_arr_dest_day",
              "sched_route_day", "route_day_position", "sched_carrier_origin_day", "carrier_origin_day_position",
              "minutes_since_carrier_first_dep"]
ADVERSE_SQL = """(coalesce({s}_wind_speed_mps >= 12, FALSE) OR coalesce({s}_wind_gust_mps >= 18, FALSE)
  OR coalesce({s}_visibility_km < 1.6, FALSE) OR coalesce({s}_ceiling_m < 300, FALSE)
  OR coalesce({s}_thunderstorm, FALSE) OR coalesce({s}_freezing_precipitation, FALSE) OR coalesce({s}_snow, FALSE))"""


def history_columns(horizon):
    suffix = "b" if horizon == "booking" else "t"
    cols = []
    for level in HISTORY_LEVELS:
        cols += [f"h365_{level}_n_{suffix}", f"h365_{level}_disrupted_{suffix}", f"h365_{level}_cancel_{suffix}"]
    for level in SEASONAL_LEVELS:
        cols += [f"season_{level}_n", f"season_{level}_disrupted"]
    return cols


def extra_columns(horizon):
    cols = history_columns(horizon) + CONGESTION + ["holiday_days"]
    if horizon == "travel_day":
        cols += ["network_adverse_prev_hour", "network_adverse_prev_3h"]
    return cols


def us_holidays(years):
    days = []
    for y in years:
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30")
        may = pd.date_range(f"{y}-05-01", f"{y}-05-31")
        sep = pd.date_range(f"{y}-09-01", f"{y}-09-30")
        days += [pd.Timestamp(f"{y}-01-01"), may[may.dayofweek == 0][-1], pd.Timestamp(f"{y}-07-04"),
                 sep[sep.dayofweek == 0][0], nov[nov.dayofweek == 3][3], pd.Timestamp(f"{y}-12-25")]
    return pd.DatetimeIndex(sorted(days))


def holiday_days(dates):
    """Signed days from the nearest major holiday (negative = before), clipped to +-15."""
    dates = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    hol = us_holidays(range(dates.year.min() - 1, dates.year.max() + 2)).values.astype("datetime64[D]").astype(np.int64)
    d = dates.values.astype("datetime64[D]").astype(np.int64)
    pos = np.searchsorted(hol, d)
    after, before = hol[np.clip(pos, 0, len(hol) - 1)], hol[np.clip(pos - 1, 0, len(hol) - 1)]
    signed = np.where(np.abs(d - before) <= np.abs(after - d), d - before, d - after)
    return np.clip(signed, -15, 15).astype(np.int8)


def build(data_dir=DEFAULT_DATA, out_dir=None, memory_limit="22GB", log=print):
    data_dir = Path(data_dir)
    out_dir = Path(out_dir or extra_dir(data_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(data_dir / "flight_delay.duckdb"), read_only=True)
    con.execute(f"SET memory_limit='{memory_limit}'; SET preserve_insertion_order=false; SET temp_directory='{out_dir.parent / 'duckdb_tmp'}'")
    log("base table")
    con.execute(f"""CREATE TEMP TABLE base AS
      SELECT f.flight_id, f.flight_date::DATE AS d, f.carrier, f.flight_number, f.origin, f.destination,
        f.departure_hour, f.arrival_hour, f.origin_is_core,
        (f.scheduled_departure_hhmm::INT // 100) * 60 + f.scheduled_departure_hhmm::INT % 100 AS dep_min,
        date_trunc('hour', f.prediction_cutoff_utc) AS cutoff_hour,
        {ADVERSE_SQL.format(s='origin')} AS origin_adverse,
        l.is_cancelled::INT AS cancelled,
        CASE WHEN l.is_cancelled = 1 OR l.is_diverted = 1 OR l.delay_class = 2 THEN 1
             WHEN l.delay_class IS NOT NULL THEN 0 END AS disrupted
      FROM travel_day_features f JOIN labels l USING (flight_id)""")

    # Cumulative daily counts per level key; windows are differences of two as-of lookups.
    for level, key in HISTORY_LEVELS.items():
        log(f"history {level}")
        con.execute(f"""CREATE OR REPLACE TEMP TABLE cum_{level} AS
          WITH daily AS (SELECT {key.format(a='')} AS k, d, count(*) n, count(disrupted) known, sum(disrupted) dis, sum(cancelled) can
                         FROM base GROUP BY ALL)
          SELECT k, d, sum(n) OVER w n, sum(known) OVER w known, sum(dis) OVER w dis, sum(can) OVER w can
          FROM daily WINDOW w AS (PARTITION BY k ORDER BY d ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)""")

    log("network weather")
    con.execute("""CREATE TEMP TABLE net AS
      WITH a AS (SELECT cutoff_hour, origin, bool_or(origin_adverse) adv FROM base WHERE origin_is_core GROUP BY ALL),
           h AS (SELECT cutoff_hour, count(*) FILTER (WHERE adv) n_adv FROM a GROUP BY ALL)
      SELECT cutoff_hour + INTERVAL 1 HOUR AS cutoff_hour, n_adv AS network_adverse_prev_hour FROM h""")
    con.execute("""CREATE TEMP TABLE net3 AS
      SELECT n0.cutoff_hour, n0.network_adverse_prev_hour,
             greatest(n0.network_adverse_prev_hour, coalesce(n1.network_adverse_prev_hour,0),
                      coalesce(n2.network_adverse_prev_hour,0)) AS network_adverse_prev_3h
      FROM net n0 LEFT JOIN net n1 ON n1.cutoff_hour = n0.cutoff_hour - INTERVAL 1 HOUR
                  LEFT JOIN net n2 ON n2.cutoff_hour = n0.cutoff_hour - INTERVAL 2 HOUR""")

    years = [r[0] for r in con.execute("SELECT DISTINCT year(d) FROM base ORDER BY 1").fetchall()]
    for year in years:
        months = pd.period_range(f"{year}-01", f"{year}-12", freq="M")
        if all((out_dir / f"{m}.parquet").exists() for m in months):
            continue
        log(f"year {year}")
        lo, hi = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31")
        con.execute(f"CREATE OR REPLACE TEMP TABLE yb AS SELECT * FROM base WHERE d BETWEEN DATE '{lo:%Y-%m-%d}' AND DATE '{hi:%Y-%m-%d}'")
        selects, joins = [], []

        def window(level, start, end, name, table):
            """Sum over days (q.d - start, q.d - end]: difference of two as-of cumulative lookups.
            The cumulative table is cut to the needed date range plus each key's last row before it."""
            first = lo - pd.Timedelta(days=start + 1)
            last = hi - pd.Timedelta(days=end)
            con.execute(f"""CREATE OR REPLACE TEMP TABLE c AS
              SELECT * FROM cum_{level} WHERE d BETWEEN DATE '{first:%Y-%m-%d}' AND DATE '{last:%Y-%m-%d}'
              UNION ALL SELECT * FROM cum_{level} WHERE d < DATE '{first:%Y-%m-%d}'
                QUALIFY row_number() OVER (PARTITION BY k ORDER BY d DESC) = 1""")
            con.execute(f"""CREATE OR REPLACE TEMP TABLE {table} AS
              SELECT q.k, q.d, (coalesce(u.n,0)-coalesce(l.n,0))::INT AS {name}_n,
                ((coalesce(u.dis,0)-coalesce(l.dis,0)) / nullif(coalesce(u.known,0)-coalesce(l.known,0),0))::FLOAT AS {name}_disrupted,
                ((coalesce(u.can,0)-coalesce(l.can,0)) / nullif(coalesce(u.n,0)-coalesce(l.n,0),0))::FLOAT AS {name}_cancel
              FROM (SELECT DISTINCT {HISTORY_LEVELS[level].format(a='')} AS k, d, d - {end} AS e, d - {start} AS s FROM yb) q
              ASOF LEFT JOIN c u ON q.k = u.k AND q.e >= u.d
              ASOF LEFT JOIN c l ON q.k = l.k AND q.s >= l.d""")
            joins.append(f"LEFT JOIN {table} ON {table}.k = {HISTORY_LEVELS[level].format(a='o.')} AND {table}.d = o.d")

        for horizon, lag in [("t", TRAVEL_LAG), ("b", BOOKING_LAG)]:
            for level in HISTORY_LEVELS:
                name, table = f"h365_{level}", f"w_{level}_{horizon}"
                window(level, lag + 365, lag, name, table)
                selects += [f"{table}.{name}_n AS {name}_n_{horizon}", f"{table}.{name}_disrupted AS {name}_disrupted_{horizon}",
                            f"{table}.{name}_cancel AS {name}_cancel_{horizon}"]
        for level in SEASONAL_LEVELS:
            table = f"s_{level}"
            window(level, 365 + 16, 365 - 15, "season", table)
            selects += [f"{table}.season_n AS season_{level}_n", f"{table}.season_disrupted AS season_{level}_disrupted"]

        con.execute("""CREATE OR REPLACE TEMP TABLE yo AS SELECT flight_id, d, carrier, flight_number, origin, destination,
            departure_hour, arrival_hour, cutoff_hour,
            count(*) OVER (PARTITION BY origin, d, departure_hour)::SMALLINT AS sched_dep_origin_hour,
            count(*) OVER (PARTITION BY destination, d, arrival_hour)::SMALLINT AS sched_arr_dest_hour,
            count(*) OVER (PARTITION BY origin, d)::SMALLINT AS sched_dep_origin_day,
            count(*) OVER (PARTITION BY destination, d)::SMALLINT AS sched_arr_dest_day,
            count(*) OVER (PARTITION BY origin, destination, d)::SMALLINT AS sched_route_day,
            (row_number() OVER (PARTITION BY origin, destination, d ORDER BY dep_min, flight_id))::SMALLINT AS route_day_position,
            count(*) OVER (PARTITION BY carrier, origin, d)::SMALLINT AS sched_carrier_origin_day,
            (row_number() OVER (PARTITION BY carrier, origin, d ORDER BY dep_min, flight_id))::SMALLINT AS carrier_origin_day_position,
            (dep_min - min(dep_min) OVER (PARTITION BY carrier, origin, d))::SMALLINT AS minutes_since_carrier_first_dep
          FROM yb""")
        for m in months:
            path = out_dir / f"{m}.parquet"
            if path.exists():
                continue
            df = con.execute(f"""SELECT o.flight_id, o.d AS flight_date, {', '.join('o.' + c for c in CONGESTION)},
                  n.network_adverse_prev_hour::SMALLINT AS network_adverse_prev_hour,
                  n.network_adverse_prev_3h::SMALLINT AS network_adverse_prev_3h, {', '.join(selects)}
                FROM (SELECT * FROM yo WHERE d >= DATE '{m.start_time:%Y-%m-%d}' AND d <= DATE '{m.end_time:%Y-%m-%d}') o
                LEFT JOIN net3 n ON n.cutoff_hour = o.cutoff_hour {' '.join(joins)}""").fetchdf()
            if df.empty:
                continue
            df["holiday_days"] = holiday_days(df.flight_date)
            df.drop(columns="flight_date").to_parquet(path, index=False)
            log(f"wrote {path.name}: {len(df):,} rows")
    con.close()
