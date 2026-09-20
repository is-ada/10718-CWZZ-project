#!/usr/bin/env python
"""Reproduce the entire data delivery, or resume one stage."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flight_delay.download import download_bts
from flight_delay.flights import process_bts
from flight_delay.weather import process_weather
from flight_delay.features import build_features_parallel, create_database
from validate_data import validate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "download", "flights", "weather", "features", "catalog", "validate"], default="all")
    parser.add_argument("--verify-downloads", action="store_true")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent feature-building years; use 1 for lower memory use")
    args = parser.parse_args()
    config = json.loads((ROOT / "config/data.json").read_text())
    root = ROOT / "data"
    for directory in ["raw/reference", "reports", "processed", "interim"]:
        (root / directory).mkdir(parents=True, exist_ok=True)
    if args.stage in ["all", "download"]:
        download_bts(root, config)
    if args.stage in ["all", "flights"]:
        process_bts(root, config)
    if args.stage in ["all", "weather"]:
        process_weather(root, config)
    if args.stage in ["all", "features"]:
        build_features_parallel(root, config, workers=args.workers)
    if args.stage in ["all", "features", "catalog"]:
        create_database(root)
    if args.stage in ["all", "validate"]:
        validate(root, args.verify_downloads)
