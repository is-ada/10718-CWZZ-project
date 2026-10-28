"""Build the engineered ML features (flight_delay.ml_features) into data/processed/ml_extra/
(or $CWZZ_ML_EXTRA).

    python scripts/build_ml_features.py

Resumable: months already written are skipped. Needs the `models` data profile.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flight_delay import ml_features  # noqa: E402

if __name__ == "__main__":
    t0 = time.time()
    ml_features.build(log=lambda m: print(f"[{time.time() - t0:7.0f}s] {m}", flush=True))
