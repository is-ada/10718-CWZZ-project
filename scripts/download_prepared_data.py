#!/usr/bin/env python
"""Restore and verify prepared data from the repository's private/public release."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flight_delay.release_data import RELEASE_TAG, restore_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/releases" / (RELEASE_TAG + ".json"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--profile", choices=["all", "models"], default="all")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--keep-archives", action="store_true")
    args = parser.parse_args()
    restore_data(args.manifest, args.data_dir, profile=args.profile,
                 verify_only=args.verify_only, keep_archives=args.keep_archives)
