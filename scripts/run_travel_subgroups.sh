#!/usr/bin/env bash
# Travel-day subgroups: retrain each clean test year's MAE-selected model and the baselines for its test
# quarters, keep per-day absolute errors by pre-departure subgroup, then pool with day-bootstrap intervals.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
TLOGS=results/ml_v2/travel_minutes/logs
export CWZZ_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
pids=()
for w in $(seq 1 10); do
  "$PY" scripts/run_travel_minutes.py subgroups > "$TLOGS/subgroups_w$w.log" 2>&1 & pids+=($!)
  sleep 10
done
for p in "${pids[@]}"; do wait "$p"; done
"$PY" scripts/run_travel_minutes.py subgroup_report > "$TLOGS/subgroup_report.log" 2>&1 || echo "report failed"
echo "subgroups: $(ls results/ml_v2/travel_minutes/subgroups/*.parquet | wc -l) of 14 quarters"
