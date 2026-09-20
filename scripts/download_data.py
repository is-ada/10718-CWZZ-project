#!/usr/bin/env python
"""Download every published BTS month in the configured project period."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flight_delay.download import download_bts

if __name__ == "__main__":
    download_bts(ROOT / "data", json.loads((ROOT / "config/data.json").read_text()))
