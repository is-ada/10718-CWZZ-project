#!/usr/bin/env python
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flight_delay.weather import process_weather

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch-flights", action="store_true")
    args = parser.parse_args()
    process_weather(ROOT / "data", json.loads((ROOT / "config/data.json").read_text()), watch=args.watch_flights)
