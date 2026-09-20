#!/usr/bin/env python
"""Create deterministic data bundles and a version-controlled checksum manifest."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flight_delay.release_data import RELEASE_TAG, package_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=RELEASE_TAG)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    package_data(ROOT / "data", ROOT / "data/release_assets" / args.tag,
                 ROOT / "data/releases" / (args.tag + ".json"), tag=args.tag, workers=args.workers)
