import json

import pandas as pd
import pytest

from flight_delay.booking import build_booking_dataset
from flight_delay.dataset import empirical_probabilities, weather_checklist
from flight_delay.flights import SOURCE_COLUMNS, normalize_flights
from flight_delay.weather import WEATHER_FEATURES


@pytest.fixture
def booking_data(tmp_path):
    config = {"core_airports": ["ORD", "JFK"], "prediction_hours_before_departure": 2,
              "booking_horizon_days": 30, "history_reporting_lag_days": 2,
              "history_window_days": 3, "weather_latency_minutes": 15,
              "weather_max_age_hours": 3, "start_year": 2016,
              "train_end": "2023-12-31", "validation_end": "2024-12-31", "test_end": "2025-12-31"}
    dates = [("2024-01-04", 1, None), ("2024-01-06", 1, None), ("2024-01-07", 0, 0),
             ("2024-01-08", 1, None), ("2024-02-05", 0, 30), ("2024-02-06", 0, 90),
             ("2024-02-07", 1, None), ("2024-02-08", 1, None), ("2024-03-01", 0, 10)]
    rows = []
    for date, cancelled, delay in dates:
        row = {c: None for c in SOURCE_COLUMNS}
        row.update(FlightDate=date, Reporting_Airline="AA", Flight_Number_Reporting_Airline="1",
                   Origin="ORD", Dest="JFK", CRSDepTime="1000", CRSArrTime="1300", CRSElapsedTime="120",
                   Cancelled=cancelled, Diverted=0, ArrDelay=delay)
        rows.append(row)
    airports = {"ORD": {"tz": "America/Chicago"}, "JFK": {"tz": "America/New_York"}}
    flights, _ = normalize_flights(pd.DataFrame(rows), airports, config)
    (tmp_path / "interim/flights").mkdir(parents=True)
    for month, group in flights.groupby(flights.flight_date.dt.strftime("%Y-%m")):
        group.to_parquet(tmp_path / f"interim/flights/{month}.parquet", index=False)
    (tmp_path / "processed").mkdir()
    (tmp_path / "processed/feature_schema.json").write_text(json.dumps({"config": config}))
    pd.DataFrame({"airport": ["ORD", "JFK"], "station_id": ["A", "B"]}).to_parquet(tmp_path / "processed/airports.parquet")
    weather_rows = []
    for station, timestamp, temperature in [("A", "2024-01-10T09:30Z", 5), ("A", "2024-01-10T09:50Z", 99),
                                            ("A", "2024-01-10T12:00Z", 99), ("B", "2024-01-10T05:00Z", 99),
                                            ("A", "2024-02-10T09:45Z", 9), ("B", "2024-02-10T09:30Z", 8)]:
        row = {c: 1.0 for c in WEATHER_FEATURES}
        row.update(station_id=station, observation_utc=pd.Timestamp(timestamp), report_type="FM-15", source="x",
                   temperature_c=temperature, thunderstorm=False, freezing_precipitation=False)
        weather_rows.append(row)
    weather = pd.DataFrame(weather_rows)
    (tmp_path / "interim/weather/2024").mkdir(parents=True)
    for station, group in weather.groupby("station_id"):
        group.to_parquet(tmp_path / f"interim/weather/2024/{station}.parquet", index=False)
    target_id = flights.loc[flights.flight_date.eq(pd.Timestamp("2024-03-01")), "flight_id"].iloc[0]
    return tmp_path, target_id


def test_per_query_history_weather_and_separate_labels(booking_data, tmp_path):
    root, flight_id = booking_data
    requests = pd.DataFrame({"query_id": ["later", "earlier", "repeat"], "flight_id": [flight_id] * 3,
                             "booking_time": ["2024-02-10T05:00-05:00", "2024-01-10T10:00Z", "2024-01-10T10:00Z"]})
    dataset = build_booking_dataset(requests, include_weather=True, data_dir=root)
    rows = dataset.features
    assert rows.query_id.tolist() == ["later", "earlier", "repeat"]
    assert rows.history_global_n_flights.tolist() == [3, 2, 2]
    assert rows.history_flight_n_flights.tolist() == [3, 2, 2]
    assert rows.history_route_cancel_rate.tolist() == pytest.approx([1/3, 1/2, 1/2])
    assert rows.history_carrier_delay_ge60_rate.tolist() == pytest.approx([.5, 0, 0])
    assert rows.origin_temperature_c.tolist() == [9, 5, 5]
    assert rows.destination_weather_missing.tolist() == [False, True, True]
    X, y, meta = dataset.for_task()
    assert len(X.columns) == 89 and len(X) == 3 and y.tolist() == [0, 0, 0]
    assert not set(["flight_id", "query_id", "delay_class", "arrival_delay_minutes", "is_cancelled", "tail_number"]) & set(X)
    assert meta.query_id.tolist() == requests.query_id.tolist()
    assert empirical_probabilities(X).p_cancelled.between(0, 1).all()
    assert weather_checklist(X).destination_weather_unknown.tolist() == [False, True, True]
    output = dataset.save(tmp_path / "query_export")
    prompts = [json.loads(line) for line in (output / "inputs.jsonl").read_text().splitlines()]
    assert [p["query_id"] for p in prompts] == requests.query_id.tolist()
    assert all("is_cancelled" not in p["input"] and "delay_class" not in p["input"] for p in prompts)
    assert len(pd.read_parquet(output / "features.parquet")) == 3
    assert len(pd.read_parquet(output / "labels.parquet")) == 3


def test_future_outcome_and_weather_changes_cannot_change_features(booking_data):
    root, flight_id = booking_data
    requests = pd.DataFrame({"flight_id": [flight_id]})
    before = build_booking_dataset(requests, booking_time="2024-01-10T10:00Z", include_weather=True, data_dir=root)
    for path in (root / "interim/flights").glob("*.parquet"):
        df = pd.read_parquet(path)
        future = df.flight_date.ge(pd.Timestamp("2024-01-08"))
        df.loc[future, ["is_cancelled", "arrival_delay_minutes", "delay_class"]] = [0, 999, 2]
        df.to_parquet(path, index=False)
    path = root / "interim/weather/2024/A.parquet"
    df = pd.read_parquet(path)
    df.loc[df.observation_utc.gt(pd.Timestamp("2024-01-10T09:45Z")), "temperature_c"] = -99
    df.to_parquet(path, index=False)
    after = build_booking_dataset(requests, booking_time="2024-01-10T10:00Z", include_weather=True, data_dir=root)
    pd.testing.assert_frame_equal(before.features, after.features)


def test_scalar_relative_and_window_selection(booking_data):
    root, flight_id = booking_data
    requests = pd.DataFrame({"flight_id": [flight_id]})
    relative = build_booking_dataset(requests, lead_time_hours=20 * 24 + 6, data_dir=root)
    scalar = build_booking_dataset(requests, booking_time="2024-02-10T10:00Z", data_dir=root)
    pd.testing.assert_frame_equal(relative.features, scalar.features)
    string_requests = requests.astype({"flight_id": "string"})
    typed = build_booking_dataset(string_requests, booking_time="2024-02-10T10:00Z", data_dir=root)
    pd.testing.assert_frame_equal(scalar.features, typed.features)
    pd.testing.assert_frame_equal(scalar.labels, typed.labels)
    assert len(relative.schema["feature_columns"]) == 47
    assert relative.features.lead_time_hours.iloc[0] == 486
    longer = build_booking_dataset(requests, booking_time="2024-01-10T10:00Z", history_window_days=4, data_dir=root)
    assert longer.features.history_global_n_flights.iloc[0] == 3


@pytest.mark.parametrize("kwargs,match", [
    ({"booking_time": "2024-01-10 10:00"}, "timezone"),
    ({"booking_time": "2024-03-01T16:00Z"}, "strictly before"),
    ({"booking_time": "2024-03-02T00:00Z"}, "strictly before"),
    ({"lead_time_hours": 0}, "positive"),
    ({"lead_time_hours": float("nan")}, "positive"),
    ({"booking_time": "2024-01-10T10:00Z", "lead_time_hours": 24}, "exactly one"),
    ({"booking_time": "2024-01-10T10:00Z", "history_window_days": -1}, "positive"),
])
def test_invalid_times_are_rejected(booking_data, kwargs, match):
    root, flight_id = booking_data
    with pytest.raises(ValueError, match=match):
        build_booking_dataset(pd.DataFrame({"flight_id": [flight_id]}), data_dir=root, **kwargs)


def test_missing_history_and_missing_station_weather_are_explicit(booking_data):
    root, flight_id = booking_data
    result = build_booking_dataset(pd.DataFrame({"flight_id": [flight_id]}), booking_time="2015-12-01T10:00Z",
                                   include_weather=True, data_dir=root)
    assert result.features.history_global_n_flights.iloc[0] == 0
    assert not result.features.history_full_window_available.iloc[0]
    assert result.features.origin_weather_missing.iloc[0]
    assert result.features.destination_weather_missing.iloc[0]
    assert result.for_task()[0].empty
    assert len(result.for_task(ready_only=False)[0]) == 1


def test_weather_uses_booking_year_not_flight_year(booking_data):
    root, flight_id = booking_data
    (root / "interim/weather/2023").mkdir()
    path = root / "interim/weather/2024/A.parquet"
    df = pd.read_parquet(path).iloc[:1].copy()
    df["observation_utc"] = pd.Timestamp("2023-12-31T09:30Z")
    df["temperature_c"] = -3
    df.to_parquet(root / "interim/weather/2023/A.parquet", index=False)
    # Supply the requested historical month as a genuinely empty source partition.
    pd.read_parquet(root / "interim/flights/2024-01.parquet").iloc[:0].to_parquet(root / "interim/flights/2023-12.parquet", index=False)
    result = build_booking_dataset(pd.DataFrame({"flight_id": [flight_id]}), booking_time="2023-12-31T10:00Z",
                                   include_weather=True, data_dir=root)
    assert result.features.origin_temperature_c.iloc[0] == -3


def test_missing_history_partition_fails_instead_of_silent_zero(booking_data):
    root, flight_id = booking_data
    (root / "interim/flights/2024-01.parquet").unlink()
    with pytest.raises(RuntimeError, match="Missing historical flight partitions"):
        build_booking_dataset(pd.DataFrame({"flight_id": [flight_id]}), booking_time="2024-01-10T10:00Z", data_dir=root)


def test_weather_staleness_is_exact_for_subminute_booking_time(booking_data):
    root, flight_id = booking_data
    path = root / "interim/weather/2024/A.parquet"
    weather = pd.read_parquet(path).iloc[:1].copy()
    weather["observation_utc"] = pd.Timestamp("2024-01-10T07:00Z")
    weather.to_parquet(path, index=False)
    requests = pd.DataFrame({"flight_id": [flight_id]})
    boundary = build_booking_dataset(requests, booking_time="2024-01-10T10:00Z", include_weather=True, data_dir=root)
    assert not boundary.features.origin_weather_missing.iloc[0]
    stale = build_booking_dataset(requests, booking_time="2024-01-10T10:00:01Z", include_weather=True, data_dir=root)
    assert stale.features.origin_weather_missing.iloc[0]


def test_repeated_requests_need_unique_query_ids_and_unknown_flights_fail(booking_data):
    root, flight_id = booking_data
    with pytest.raises(ValueError, match="unique"):
        build_booking_dataset(pd.DataFrame({"flight_id": [flight_id, flight_id]}),
                              booking_time="2024-01-10T10:00Z", data_dir=root)
    with pytest.raises(ValueError, match="Unknown flight_id"):
        build_booking_dataset(pd.DataFrame({"flight_id": ["missing"]}),
                              booking_time="2024-01-10T10:00Z", data_dir=root)
