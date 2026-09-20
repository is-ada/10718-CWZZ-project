"""LCDv2 hourly-only parsing; standard-time, SI units, no daily summaries."""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .download import LCD_ROOT, download, log
from .flights import station_mapping

PROCESSING_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

NUMERIC_FIELDS = {
    "HourlyDryBulbTemperature": "temperature_c",
    "HourlyDewPointTemperature": "dew_point_c",
    "HourlyRelativeHumidity": "relative_humidity_pct",
    "HourlyWindSpeed": "wind_speed_mps",
    "HourlyWindGustSpeed": "wind_gust_mps",
    "HourlyWindDirection": "wind_direction_deg",
    "HourlyVisibility": "visibility_km",
    "HourlyAltimeterSetting": "altimeter_hpa",
    "HourlyStationPressure": "station_pressure_hpa",
    "HourlyPrecipitation": "precipitation_mm",
}
WEATHER_COLUMNS = ["STATION", "DATE", "REPORT_TYPE", "SOURCE", "HourlySkyConditions", "HourlyPresentWeatherType", "REM", *NUMERIC_FIELDS]
WEATHER_FEATURES = [*NUMERIC_FIELDS.values(), "precipitation_trace", "ceiling_m", "no_ceiling_reported", "thunderstorm", "snow", "freezing_precipitation", "fog", "rain", "numeric_quality_flag_count"]


def numeric_value(series):
    """Drop suspect/error flags instead of silently turning them into clean values."""
    clean = series.astype("string").str.strip()
    valid = clean.str.fullmatch(r"[+-]?\d+(?:\.\d+)?", na=False)
    return pd.to_numeric(clean.where(valid), errors="coerce")


def parse_weather(df, station_id, offset_hours):
    source_rows = len(df)
    df = df[df.REPORT_TYPE.isin(["FM-15", "FM-16"])].copy()
    if len(df) and not df.STATION.eq(station_id).all():
        raise ValueError(f"Unexpected station in {station_id}")
    out = pd.DataFrame(index=df.index)
    out["station_id"] = station_id
    lcd_time = pd.to_datetime(df.DATE, errors="coerce", utc=True)
    # The explicit METAR UTC timestamp is authoritative. Some LCDv2 station files
    # (e.g. Lake Charles USW00003937) unexpectedly use UTC in DATE, not LST.
    token = df.REM.fillna("").str.extract(r"(?:METAR|SPECI)\s+[A-Z0-9]{4}\s+(\d{2})(\d{2})(\d{2})Z")
    day, hour, minute = [pd.to_numeric(token[i], errors="coerce") for i in range(3)]
    valid_token = day.between(1,31) & hour.between(0,23) & minute.between(0,59)
    month_start = lcd_time.dt.tz_localize(None).dt.to_period("M").dt.to_timestamp().dt.tz_localize("UTC")
    metar = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    best_distance = pd.Series(float("inf"), index=df.index)
    for shift in [-1, 0, 1]:
        base = month_start + pd.DateOffset(months=shift)
        candidate = base + pd.to_timedelta(day - 1, unit="d") + pd.to_timedelta(hour, unit="h") + pd.to_timedelta(minute, unit="m")
        distance = (candidate - lcd_time).abs().dt.total_seconds()
        take = valid_token & candidate.dt.month.eq(base.dt.month) & distance.lt(best_distance) & distance.le(18*3600)
        metar.loc[take] = candidate.loc[take]
        best_distance.loc[take] = distance.loc[take]
    offsets = ((lcd_time - metar).dt.total_seconds() / 3600).dropna()
    counts = offsets.round(3).value_counts()
    inferred_offset = float(counts.index[0]) if len(counts) else float(offset_hours)
    consistent_offset = len(offsets) >= 50 and counts.iloc[0] / len(offsets) >= .98
    # If no reliable station-year conversion can be established, un-timestamped
    # observations stay unknown rather than being shifted by a guessed offset.
    fallback_offset = inferred_offset if consistent_offset else float(offset_hours)
    fallback = lcd_time - pd.Timedelta(hours=fallback_offset)
    if len(offsets) >= 50 and not consistent_offset:
        fallback[:] = pd.NaT
    out["observation_utc"] = metar.fillna(fallback)
    out["timestamp_basis"] = np.where(metar.notna(), "METAR_UTC", "LCD_inferred_offset" if consistent_offset else "LCD_standard_offset")
    out["report_type"] = df.REPORT_TYPE
    out["source"] = df.SOURCE
    flags = pd.Series(0, index=df.index)
    for raw, name in NUMERIC_FIELDS.items():
        values = df[raw].replace("T", "0") if raw == "HourlyPrecipitation" else df[raw]
        out[name] = numeric_value(values).astype("float32")
        flags += (values.notna() & values.ne("") & out[name].isna()).astype(int)
    bounds = {"temperature_c": (-90, 65), "dew_point_c": (-100, 65), "relative_humidity_pct": (0, 100),
              "wind_speed_mps": (0, 150), "wind_gust_mps": (0, 150), "wind_direction_deg": (0, 360),
              "visibility_km": (0, 200), "altimeter_hpa": (800, 1100), "station_pressure_hpa": (450, 1100),
              "precipitation_mm": (0, 500)}
    for col, (low, high) in bounds.items():
        invalid = out[col].notna() & ~out[col].between(low, high)
        flags += invalid.astype(int)
        out.loc[invalid, col] = np.nan
    out["numeric_quality_flag_count"] = flags.astype("int16")
    out["precipitation_trace"] = df.HourlyPrecipitation.eq("T")
    sky = df.HourlySkyConditions.fillna("")
    def ceiling(value):
        heights = re.findall(r"(?:BKN|OVC|VV):\d{2}\s+(\d+(?:\.\d+)?)", value)
        return min(map(float, heights)) * 100 if heights else np.nan
    out["ceiling_m"] = sky.map(ceiling).astype("float32")
    out["no_ceiling_reported"] = sky.str.contains(r"CLR|FEW|SCT", regex=True) & ~sky.str.contains(r"BKN|OVC|VV", regex=True)
    weather = df.HourlyPresentWeatherType.fillna("")
    out["present_weather"] = weather
    out["sky_conditions"] = sky
    for name, pattern in {"thunderstorm": "TS", "snow": "SN|SG|PL", "freezing_precipitation": "FZRA|FZDZ", "fog": "FG", "rain": "RA|DZ"}.items():
        out[name] = weather.str.contains(pattern, regex=True)
    mismatches = int(((lcd_time - pd.Timedelta(hours=offset_hours)) != metar)[metar.notna()].sum())
    dropped_timestamps = int(out.observation_utc.isna().sum())
    out = out.dropna(subset=["observation_utc"])
    out["_completeness"] = out[list(NUMERIC_FIELDS.values())].notna().sum(axis=1)
    out = out.sort_values(["observation_utc", "_completeness", "report_type", "source"], kind="stable")
    before = len(out)
    out = out.drop_duplicates(["station_id", "observation_utc"], keep="last").drop(columns="_completeness").reset_index(drop=True)
    report = {"station_id": station_id, "source_rows": source_rows, "hourly_rows": len(out),
              "duplicate_observations_removed": before - len(out), "utc_metar_checked": int(metar.notna().sum()),
              "utc_metar_mismatches": mismatches, "ambiguous_timestamps_dropped": dropped_timestamps,
              "inferred_lcd_utc_offset_hours": inferred_offset,
              "expected_standard_utc_offset_hours": float(offset_hours),
              "lcd_offset_consistent": bool(consistent_offset),
              "min_observation_utc": None if out.empty else str(out.observation_utc.min()),
              "max_observation_utc": None if out.empty else str(out.observation_utc.max()),
              "null_fraction": {c: None if out.empty else float(out[c].isna().mean()) for c in NUMERIC_FIELDS.values()}}
    return out, report


def download_and_process_station_year(root, station_id, year, offset_hours):
    output = root / f"interim/weather/{year}/{station_id}.parquet"
    report_path = output.with_suffix(".json")
    filename = f"LCD_{station_id}_{year}.csv"
    path = root / f"raw/noaa_lcdv2/{year}" / filename
    source_manifest = path.with_suffix(".csv.json")
    source_hash = json.loads(source_manifest.read_text()).get("sha256") if source_manifest.exists() else None
    signature = hashlib.sha256((PROCESSING_SOURCE_SHA256 + str(offset_hours)).encode()).hexdigest()
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if (output.exists() and path.exists() and report.get("processing_signature") == signature
                and source_hash and report.get("source_sha256") == source_hash) or report.get("status") == "not_available":
            return report
    info = download(f"{LCD_ROOT}/access/{year}/{filename}", path, optional=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    if info.get("status") == "not_available":
        report = {"year": year, "station_id": station_id, **info}
    else:
        df = pd.read_csv(path, usecols=WEATHER_COLUMNS, dtype=str)
        out, report = parse_weather(df, station_id, offset_hours)
        out.to_parquet(output.with_suffix(".part"), index=False, compression="zstd")
        output.with_suffix(".part").replace(output)
        report.update(year=year, status="processed", source_sha256=info["sha256"], processing_signature=signature)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def process_weather(root, config, watch=False):
    """Start weather downloads as soon as flight endpoints are discovered."""
    submitted = set()
    pending = {}
    completed = []
    errors = []
    with cf.ThreadPoolExecutor(max_workers=config["download_workers"]) as pool:
        while True:
            codes = set(config["core_airports"])
            for p in (root / "interim/flights").glob("*.json"):
                codes.update(json.loads(p.read_text())["airports"])
            mapping = station_mapping(root, codes)
            csv_path = root / "reports/airport_weather_mapping.csv"
            csv_text = mapping.to_csv(index=False)
            if not csv_path.exists() or csv_path.read_text() != csv_text or not (root / "processed/airports.parquet").exists():
                csv_path.write_text(csv_text)
                mapping.to_parquet(root / "processed/airports.part", index=False)
                (root / "processed/airports.part").replace(root / "processed/airports.parquet")
            stations = mapping.dropna(subset=["station_id"]).drop_duplicates("station_id")
            for row in stations.itertuples():
                # Previous December is needed for early January's two-hour cutoff.
                for year in range(config["start_year"] - 1, config["end_year"] + 1):
                    key = row.station_id, year
                    if key not in submitted:
                        f = pool.submit(download_and_process_station_year, root, row.station_id, year, row.standard_utc_offset_hours)
                        pending[f] = key
                        submitted.add(key)
            finished_flights = (root / "reports/flights_quality.json").exists()
            for future in list(pending):
                if future.done():
                    key = pending.pop(future)
                    try:
                        completed.append(future.result())
                    except Exception as exc:
                        errors.append({"station_id": key[0], "year": key[1], "error": repr(exc)})
                        log(f"Weather failure {key}: {exc}")
            log(f"Weather: {len(completed)}/{len(submitted)} station-years ready, {len(errors)} failures; {len(codes)} airports")
            if not pending and (finished_flights or not watch):
                break
            time.sleep(20)
    (root / "reports/weather_quality.json").write_text(json.dumps(completed, indent=2) + "\n")
    (root / "reports/weather_errors.json").write_text(json.dumps(errors, indent=2) + "\n")
    if errors:
        raise RuntimeError(f"{len(errors)} station-years failed; see data/reports/weather_errors.json; rerun to retry")
    return completed
