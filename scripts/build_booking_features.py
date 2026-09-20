#!/usr/bin/env python
"""Generate custom booking-time features from CSV/Parquet requests."""
import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flight_delay.booking import build_booking_dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", required=True, type=Path, help="CSV/Parquet: flight_id, optional booking_time and query_id")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--booking-time", help="One ISO timestamp with timezone for all requested flights")
    timing.add_argument("--lead-time-hours", type=float, help="Positive hours before each flight's scheduled departure")
    parser.add_argument("--include-weather", action="store_true", help="Add weather observed before booking, never future-flight weather")
    parser.add_argument("--history-window-days", type=int, help="Past window size; defaults to the processed snapshot configuration")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    requests = (pd.read_parquet(args.requests) if args.requests.suffix.lower() == ".parquet"
                else pd.read_csv(args.requests, dtype={"flight_id": "string", "query_id": "string"}))
    dataset = build_booking_dataset(requests, booking_time=args.booking_time, lead_time_hours=args.lead_time_hours,
                                    include_weather=args.include_weather, history_window_days=args.history_window_days,
                                    data_dir=args.data_dir)
    dataset.save(args.output)
    print(f"Saved {len(dataset.features):,} booking queries, {len(dataset.schema['feature_columns'])} features to {args.output}")
