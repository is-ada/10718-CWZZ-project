"""Flight normalization and airport/station reference data."""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import airportsdata
import numpy as np
import pandas as pd

from .download import log

SOURCE_COLUMNS = {
    "FlightDate": "flight_date", "Reporting_Airline": "carrier",
    "DOT_ID_Reporting_Airline": "carrier_dot_id",
    "Flight_Number_Reporting_Airline": "flight_number",
    "Origin": "origin", "Dest": "destination",
    "OriginAirportID": "origin_airport_id", "DestAirportID": "destination_airport_id",
    "CRSDepTime": "scheduled_departure_hhmm", "CRSArrTime": "scheduled_arrival_hhmm",
    "CRSElapsedTime": "scheduled_elapsed_minutes", "Distance": "distance_miles",
    "Cancelled": "is_cancelled", "Diverted": "is_diverted",
    "ArrDelay": "arrival_delay_minutes", "DepDelay": "departure_delay_minutes",
    "CancellationCode": "cancellation_code", "Tail_Number": "tail_number",
    "DepTime": "actual_departure_hhmm", "ArrTime": "actual_arrival_hhmm",
    "ActualElapsedTime": "actual_elapsed_minutes",
    "CarrierDelay": "carrier_delay_minutes", "WeatherDelay": "weather_delay_minutes",
    "NASDelay": "nas_delay_minutes", "SecurityDelay": "security_delay_minutes",
    "LateAircraftDelay": "late_aircraft_delay_minutes",
}


def airport_reference(root: Path):
    path = root / "raw/reference/airports.json"
    if not path.exists():
        path.write_text(json.dumps(airportsdata.load("IATA"), indent=2) + "\n")
    airports = json.loads(path.read_text())
    # ISN closed in 2019 and is absent from the current airportsdata snapshot.
    # Coordinates and ICAO are from the archived NOAA ISD station inventory.
    airports.setdefault("ISN", {"icao": "KISN", "iata": "ISN", "name": "Sloulin Field International Airport (closed 2019)",
                                "tz": "America/Chicago", "lat": 48.178, "lon": -103.642, "country": "US"})
    return airports


def local_schedule_to_utc(dates, hhmm, zones):
    """BTS clock uses local civil time. Ambiguous/nonexistent DST times stay null."""
    clock = pd.to_numeric(hhmm, errors="coerce")
    valid = clock.eq(2400) | (clock.ge(0) & clock.lt(2400) & (clock % 100).lt(60))
    minutes = (clock // 100) * 60 + clock % 100
    local = pd.to_datetime(dates) + pd.to_timedelta(minutes.where(valid), unit="m")
    result = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns, UTC]")
    for zone in zones.dropna().unique():
        mask = zones.eq(zone)
        result.loc[mask] = local.loc[mask].dt.tz_localize(
            zone, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    return result


def normalize_flights(df, airports, config):
    raw_rows = len(df)
    df = df.rename(columns=SOURCE_COLUMNS)
    keep = df.origin.isin(config["core_airports"]) | df.destination.isin(config["core_airports"])
    df = df.loc[keep].copy().reset_index(drop=True)
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    exact_duplicates = before - len(df)
    for c in ["carrier", "flight_number", "origin", "destination", "tail_number", "cancellation_code"]:
        df[c] = df[c].astype("string")
    df["flight_date"] = pd.to_datetime(df.flight_date)
    for c in set(df.columns) - {"flight_date", "carrier", "flight_number", "origin", "destination", "tail_number", "cancellation_code"}:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    identity_valid = df[["flight_date", "carrier", "flight_number", "origin", "destination", "scheduled_departure_hhmm"]].notna().all(axis=1)
    missing_identity = int((~identity_valid).sum())
    df = df.loc[identity_valid].copy().reset_index(drop=True)
    for c in ["is_cancelled", "is_diverted"]:
        if not df[c].isin([0, 1]).all():
            raise ValueError(f"Invalid {c} labels")
        df[c] = df[c].astype("int8")
    for side in ["origin", "destination"]:
        df[side + "_timezone"] = df[side].map(lambda code: airports.get(code, {}).get("tz"))
        df[side + "_is_core"] = df[side].isin(config["core_airports"])
    df["scheduled_departure_utc"] = local_schedule_to_utc(
        df.flight_date, df.scheduled_departure_hhmm, df.origin_timezone)
    df["scheduled_arrival_utc"] = df.scheduled_departure_utc + pd.to_timedelta(df.scheduled_elapsed_minutes, unit="m")
    df["prediction_cutoff_utc"] = df.scheduled_departure_utc - pd.Timedelta(hours=config["prediction_hours_before_departure"])
    df["booking_cutoff_utc"] = df.scheduled_departure_utc - pd.Timedelta(days=config["booking_horizon_days"])
    df["timestamp_valid"] = df.scheduled_departure_utc.notna() & df.scheduled_elapsed_minutes.gt(0)
    df["delay_label_eligible"] = df.is_cancelled.eq(0) & df.is_diverted.eq(0) & df.arrival_delay_minutes.notna()
    df["delay_class"] = pd.Series(pd.NA, index=df.index, dtype="Int8")
    m = df.delay_label_eligible
    df.loc[m, "delay_class"] = np.select(
        [df.loc[m, "arrival_delay_minutes"].lt(15), df.loc[m, "arrival_delay_minutes"].lt(60)], [0, 1], default=2).astype("int8")
    df["split"] = np.select([
        df.flight_date.le(config["train_end"]), df.flight_date.le(config["validation_end"]),
        df.flight_date.le(config["test_end"])], ["train", "validation", "test"], default="recent_test")
    key = df.flight_date.dt.strftime("%Y-%m-%d") + "|" + df.carrier + "|" + df.flight_number + "|" + df.origin + "|" + df.destination + "|" + df.scheduled_departure_hhmm.astype("Int64").astype("string")
    df["flight_id"] = key.map(lambda s: hashlib.sha256(s.encode()).hexdigest()[:24])
    duplicates = df.loc[df.flight_id.duplicated(False)]
    conflicts = duplicates.groupby("flight_id")[["is_cancelled", "is_diverted", "arrival_delay_minutes", "scheduled_elapsed_minutes", "scheduled_arrival_hhmm"]].nunique(dropna=False).gt(1).any(axis=1)
    conflict_ids = list(conflicts[conflicts].index)
    conflict_rows = int(df.flight_id.isin(conflict_ids).sum())
    df = df.loc[~df.flight_id.isin(conflict_ids)].copy()
    compatible_duplicates = int(df.flight_id.duplicated().sum())
    if compatible_duplicates:
        df["_completeness"] = df.notna().sum(axis=1)
        df = df.sort_values("_completeness", kind="stable").drop_duplicates("flight_id", keep="last").drop(columns="_completeness")
    df = df.reset_index(drop=True)
    stats = {"source_rows": raw_rows, "scope_rows_before_dedup": before, "exact_duplicates_removed": exact_duplicates,
             "compatible_duplicate_rows_collapsed": compatible_duplicates,
             "missing_identity_rows_excluded": missing_identity,
             "conflicting_key_rows_excluded": conflict_rows, "conflicting_flight_ids": conflict_ids,
             "rows": len(df), "timestamp_invalid": int((~df.timestamp_valid).sum()),
             "cancelled": int(df.is_cancelled.sum()), "diverted": int(df.is_diverted.sum()),
             "delay_label_eligible": int(df.delay_label_eligible.sum()),
             "airports": sorted(set(df.origin) | set(df.destination)),
             "missing_timezone_airports": sorted(set(df.loc[df.origin_timezone.isna(), "origin"]) | set(df.loc[df.destination_timezone.isna(), "destination"]))}
    return df, stats


def process_bts(root, config, watch=False):
    airports = airport_reference(root)
    signature = hashlib.sha256(Path(__file__).read_bytes() + json.dumps(config, sort_keys=True).encode()
                               + json.dumps(airports, sort_keys=True).encode()).hexdigest()
    index = (root / "raw/reference/bts_index.html").read_text()
    names = set(re.findall(r"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_\d{4}_\d{1,2}\.zip", index, re.I))
    names = sorted(names, key=lambda n: tuple(map(int, re.search(r"(\d{4})_(\d+)\.zip", n).groups())))
    reports = []
    for name in names:
        year, month = map(int, re.search(r"(\d{4})_(\d+)\.zip", name).groups())
        if not config["start_year"] <= year <= config["end_year"]:
            continue
        output = root / f"interim/flights/{year}-{month:02d}.parquet"
        report = output.with_suffix(".json")
        archive = root / "raw/bts" / name
        source_manifest = archive.with_suffix(".zip.json")
        source_hash = json.loads(source_manifest.read_text()).get("sha256") if source_manifest.exists() else None
        if output.exists() and report.exists():
            previous = json.loads(report.read_text())
            if previous.get("processing_signature") == signature and previous.get("source_sha256") == source_hash and source_hash:
                reports.append(previous)
                continue
        while not archive.with_suffix(".zip.json").exists():
            if not watch:
                raise FileNotFoundError(f"Download not complete: {archive}")
            time.sleep(5)
        with zipfile.ZipFile(archive) as z:
            csv_name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            with z.open(csv_name) as f:
                df = pd.read_csv(f, usecols=list(SOURCE_COLUMNS), dtype=str)
        df, stats = normalize_flights(df, airports, config)
        output.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output.with_suffix(".part"), index=False, compression="zstd")
        output.with_suffix(".part").replace(output)
        stats.update(year=year, month=month, source_archive=name, processing_signature=signature,
                     source_sha256=json.loads(source_manifest.read_text())["sha256"])
        report.write_text(json.dumps(stats, indent=2) + "\n")
        reports.append(stats)
        log(f"Flights {year}-{month:02d}: {len(df):,} in scope; {stats['timestamp_invalid']} invalid timestamps")
    (root / "reports/flights_quality.json").write_text(json.dumps(reports, indent=2) + "\n")
    return reports


def station_mapping(root, codes):
    airports = airport_reference(root)
    inventory = pd.read_csv(root / "raw/reference/isd-history.csv", dtype=str).fillna("")
    stations = {}
    for line in (root / "raw/reference/lcdv2-station-list.txt").read_text().splitlines():
        parts = line.split(maxsplit=4)
        if len(parts) == 5:
            stations[parts[0]] = {"latitude": float(parts[1]), "longitude": float(parts[2]), "name": parts[4]}
    wban = {}
    for sid in stations:
        if sid[2] == "W":
            wban.setdefault(sid[-5:], []).append(sid)
    result = []
    for code in sorted(codes):
        a = airports.get(code)
        if a is None:
            result.append({"airport": code, "station_id": None, "mapping_method": "airport_not_found"})
            continue
        row = {"airport": code, "icao": a["icao"], "airport_name": a["name"], "timezone": a["tz"],
               "airport_latitude": a["lat"], "airport_longitude": a["lon"],
               "standard_utc_offset_hours": datetime(2025, 1, 15, tzinfo=ZoneInfo(a["tz"])).utcoffset().total_seconds() / 3600}
        candidates = inventory.loc[inventory.ICAO.eq(a["icao"]) & inventory.WBAN.ne("99999")].sort_values("END", ascending=False)
        sid = None
        method = "unmapped"
        for _, candidate in candidates.iterrows():
            valid = wban.get(candidate.WBAN, [])
            if valid:
                sid = valid[0]
                method = "ICAO_to_NOAA_WBAN_to_GHCN"
                break
        if sid is None:
            valid = [s for s in stations if s[2] == "I" and s.endswith(a["icao"])]
            if valid:
                sid = valid[0]
                method = "GHCN_ICAO_identifier"
        # New airport missing from the legacy ISD inventory. Verified against
        # NOAA LCD_USW00094099_2025.csv REM fields containing "METAR KXWA".
        if code == "XWA" and sid is None:
            sid = "USW00094099"
            method = "NOAA_LCD_METAR_ICAO_verified_override"
        row.update(station_id=sid, mapping_method=method)
        if sid:
            s = stations[sid]
            dy = math.radians(s["latitude"] - a["lat"])
            dx = math.radians(s["longitude"] - a["lon"])
            h = math.sin(dy / 2)**2 + math.cos(math.radians(a["lat"])) * math.cos(math.radians(s["latitude"])) * math.sin(dx / 2)**2
            distance = 6371 * 2 * math.asin(min(1, math.sqrt(h)))
            row.update(station_name=s["name"], station_latitude=s["latitude"], station_longitude=s["longitude"], station_distance_km=distance)
            if distance > 15:
                row.update(station_id=None, mapping_method="rejected_distance_over_15km")
        result.append(row)
    return pd.DataFrame(result)
