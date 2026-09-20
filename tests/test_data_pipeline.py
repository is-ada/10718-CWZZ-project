import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from flight_delay.flights import local_schedule_to_utc, normalize_flights, SOURCE_COLUMNS
from flight_delay.weather import parse_weather, WEATHER_COLUMNS, numeric_value
from flight_delay.features import connect, history_features, join_weather
from flight_delay.weather import WEATHER_FEATURES
from flight_delay.dataset import empirical_probabilities


def test_midnight_dst_and_nonexistent_time():
    dates = pd.Series(pd.to_datetime(["2024-01-01", "2024-07-01", "2024-11-03", "2024-03-10"]))
    result = local_schedule_to_utc(dates, pd.Series([2400, 1200, 130, 230]), pd.Series(["America/New_York"] * 4))
    assert result[0] == pd.Timestamp("2024-01-02T05:00:00Z")
    assert result[1] == pd.Timestamp("2024-07-01T16:00:00Z")
    assert result[2:].isna().all()


def test_lcd_units_flags_and_standard_time():
    row = {c: "" for c in WEATHER_COLUMNS}
    row.update(STATION="USW00094846", DATE="2025-07-01T12:51:00", REPORT_TYPE="FM-15", SOURCE="343",
               HourlyDryBulbTemperature="20.0", HourlyWindSpeed="4.5s", HourlyPrecipitation="T",
               HourlySkyConditions="SCT:04 3.05 BKN:07 5.18 OVC:08 10.0",
               REM="METAR KORD 011851Z 28010KT", HourlyPresentWeatherType="TS:07 RA:02")
    daily = {**row, "REPORT_TYPE": "SOD"}
    out, report = parse_weather(pd.DataFrame([row, row, daily]), "USW00094846", -6)
    assert len(out) == 1
    assert out.observation_utc.iloc[0] == pd.Timestamp("2025-07-01T18:51Z")
    assert out.ceiling_m.iloc[0] == pytest.approx(518)
    assert out.precipitation_trace.iloc[0] and out.precipitation_mm.iloc[0] == 0
    assert pd.isna(out.wind_speed_mps.iloc[0])
    assert out.thunderstorm.iloc[0] and report["utc_metar_mismatches"] == 0


def test_missing_precipitation_is_not_zero():
    result = numeric_value(pd.Series(["", None, "0.0", "1.2s", "*", "0.5"]))
    assert result.isna().tolist() == [True, True, False, True, True, False]


def test_lcd_utc_anomaly_and_month_rollover_use_explicit_metar():
    row = {c: "" for c in WEATHER_COLUMNS}
    row.update(STATION="USW00003937", DATE="2025-01-31T23:53:00", REPORT_TYPE="FM-15", SOURCE="343",
               REM="MET083METAR KLCH 010553Z AUTO")
    out, report = parse_weather(pd.DataFrame([row]), "USW00003937", -6)
    assert out.observation_utc.iloc[0] == pd.Timestamp("2025-02-01T05:53Z")
    row.update(DATE="2025-01-01T00:53:00", REM="MET073METAR KLCH 010053Z AUTO")
    out, report = parse_weather(pd.DataFrame([row]), "USW00003937", -6)
    assert out.observation_utc.iloc[0] == pd.Timestamp("2025-01-01T00:53Z")
    assert report["utc_metar_mismatches"] == 1


def test_asof_window_excludes_future_and_expired_data():
    # Three flights in history: one too old, one in window, one on the forbidden cutoff day.
    con = connect()
    con.execute("""CREATE TABLE history AS SELECT * FROM (VALUES
      (DATE '2024-01-01','global','*',1,1,0,0,0,0,0),
      (DATE '2024-01-20','global','*',2,1,1,0,0,1,80),
      (DATE '2024-02-01','global','*',3,2,1,0,0,1,80))
      t(day,level,key,n,cancelled,completed,d0,d1,d2,delay_sum)""")
    con.execute("""CREATE TABLE target AS SELECT 'x' flight_id, DATE '2024-02-01' flight_date, 'test' split,
      TIMESTAMPTZ '2024-02-01 12:00:00Z' scheduled_departure_utc,
      TIMESTAMPTZ '2024-02-01 14:00:00Z' scheduled_arrival_utc,
      TIMESTAMPTZ '2024-02-01 10:00:00Z' prediction_cutoff_utc,
      TIMESTAMPTZ '2024-01-02 12:00:00Z' booking_cutoff_utc,
      TRUE timestamp_valid, 'AA' carrier, 1 carrier_dot_id, '1' flight_number, 'ORD' origin, 'JFK' destination,
      1200 scheduled_departure_hhmm, 1400 scheduled_arrival_hhmm, 120 scheduled_elapsed_minutes, 700 distance_miles,
      TRUE origin_is_core, TRUE destination_is_core""")
    history_features(con, {"history_reporting_lag_days": 0, "history_window_days": 30, "start_year": 2016}, "travel_day")
    row = con.execute("SELECT * FROM features").fetchdf().iloc[0]
    assert row.history_global_n_flights == 1
    assert row.history_global_cancel_rate == 0
    assert row.history_global_delay_ge60_rate == 1
    assert row.history_global_mean_arrival_delay_minutes == 80
    con.close()


def test_non_ml_probabilities_are_normalized():
    X = pd.DataFrame(index=range(2))
    for level in ["global", "carrier", "route", "flight"]:
        for metric, value in {"n_flights": 30, "n_completed": 25, "cancel_rate": .05,
                              "delay_lt15_rate": .7, "delay_15_59_rate": .2, "delay_ge60_rate": .1}.items():
            X[f"history_{level}_{metric}"] = value
    p = empirical_probabilities(X)
    assert p.p_cancelled.eq(.05).all()
    assert np.allclose(p.filter(like="p_delay_").sum(axis=1), 1)


def test_labels_boundaries_cancelled_diverted_and_missing():
    rows = []
    for i, (delay, cancelled, diverted) in enumerate([(-9,0,0),(14,0,0),(15,0,0),(59,0,0),(60,0,0),(99,1,0),(99,0,1),(None,0,0)]):
        row = {c: None for c in SOURCE_COLUMNS}
        row.update(FlightDate="2024-01-01", Reporting_Airline="AA", Flight_Number_Reporting_Airline=str(i),
                   Origin="ORD", Dest="JFK", CRSDepTime="1000", CRSArrTime="1300", CRSElapsedTime="120",
                   Cancelled=cancelled, Diverted=diverted, ArrDelay=delay)
        rows.append(row)
    config = {"core_airports":["ORD"], "prediction_hours_before_departure":2, "booking_horizon_days":30,
              "train_end":"2023-12-31", "validation_end":"2024-12-31", "test_end":"2025-12-31"}
    airports = {"ORD":{"tz":"America/Chicago"}, "JFK":{"tz":"America/New_York"}}
    out, report = normalize_flights(pd.DataFrame(rows), airports, config)
    assert out.delay_class.iloc[:5].tolist() == [0,0,1,1,2]
    assert out.delay_class.iloc[5:].isna().all()
    assert out.delay_label_eligible.sum() == 5
    # Same scheduled flight with contradictory outcomes is excluded, not guessed.
    rows.append({**rows[0], "ArrDelay": 300})
    out, report = normalize_flights(pd.DataFrame(rows), airports, config)
    assert report["conflicting_key_rows_excluded"] == 2
    assert len(out) == 7
    missing = {**rows[1], "Flight_Number_Reporting_Airline": None}
    out, report = normalize_flights(pd.DataFrame([missing]), airports, config)
    assert out.empty and report["missing_identity_rows_excluded"] == 1


def test_weather_join_respects_latency_staleness_and_destination_cutoff(tmp_path):
    (tmp_path / "processed").mkdir()
    pd.DataFrame({"airport":["AAA","BBB"], "station_id":["A","B"]}).to_parquet(tmp_path / "processed/airports.parquet")
    con = connect()
    con.execute("""CREATE TABLE features AS SELECT 'f' flight_id, 'AAA' origin, 'BBB' destination,
      TIMESTAMPTZ '2024-01-01 10:00:00Z' prediction_cutoff_utc""")
    con.execute(f"""CREATE TABLE weather AS SELECT *,
      {','.join('1.0 AS '+c for c in WEATHER_FEATURES)} FROM (VALUES
      ('A',TIMESTAMPTZ '2024-01-01 09:30:00Z'),
      ('A',TIMESTAMPTZ '2024-01-01 09:55:00Z'),
      ('A',TIMESTAMPTZ '2024-01-01 12:00:00Z'),
      ('B',TIMESTAMPTZ '2024-01-01 06:00:00Z')) t(station_id,observation_utc)""")
    join_weather(con, tmp_path, {"weather_max_age_hours":3,"weather_latency_minutes":15})
    row=con.execute('SELECT * FROM features').fetchdf().iloc[0]
    assert row.origin_weather_observation_utc == pd.Timestamp('2024-01-01T09:30Z')
    assert not row.origin_weather_missing
    assert row.destination_weather_missing and pd.isna(row.destination_temperature_c)
    con.close()
