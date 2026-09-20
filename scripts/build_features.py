#!/usr/bin/env python
import json
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flight_delay.features import build_features_parallel, create_database

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    root = ROOT / "data"
    build_features_parallel(root, json.loads((ROOT / "config/data.json").read_text()), workers=args.workers)
    create_database(root)
