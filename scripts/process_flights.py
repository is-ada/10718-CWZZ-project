#!/usr/bin/env python
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flight_delay.flights import process_bts

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true", help="Wait for the downloader's atomic completion markers")
    args = parser.parse_args()
    process_bts(ROOT / "data", json.loads((ROOT / "config/data.json").read_text()), watch=args.watch)
