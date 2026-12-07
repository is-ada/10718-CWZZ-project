#!/usr/bin/env bash
# Revised evaluation (triage-style temporal cross-validation + minutes regret), end to end.
#   scripts/run_backtest.sh            # screen -> candidates -> matrix -> audition, both horizons
# Resumable: finished screening rows and matrix quarters are skipped on a re-run.
# Tuned for a 40-core / 500 GB machine; set WORKERS / THREADS for smaller ones.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
WORKERS=${WORKERS:-6}
THREADS=${THREADS:-6}
LOGS=results/ml_v2/logs
mkdir -p "$LOGS"

threads() {  # cap every thread pool (LightGBM/forest via CWZZ_THREADS, BLAS for the MLP and LR)
  export CWZZ_THREADS=$1 OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1
}
wait_all() {  # wait for every PID; fail if any failed
  local rc=0
  for pid in "$@"; do wait "$pid" || rc=1; done
  return $rc
}

# 1. Stage-1 screening: one process per (horizon, screening quarter)
threads 9
pids=()
for h in travel_day booking; do
  for q in 2021Q3 2021Q4; do
    "$PY" scripts/run_ml.py screen --horizon "$h" --quarters "$q" > "$LOGS/screen_${h}_${q}.log" 2>&1 &
    pids+=($!)
  done
done
wait_all "${pids[@]}" || { echo "screening failed: see $LOGS/screen_*.log"; exit 1; }

# 2. Shortlist (asserts that every configuration and baseline was screened in both quarters)
for h in travel_day booking; do
  "$PY" scripts/run_ml.py candidates --horizon "$h" > "$LOGS/candidates_${h}.log" 2>&1 \
    || { echo "candidates failed for $h"; exit 1; }
done

# 3. Matrix: every candidate and baseline retrained for every quarter 2019Q1-2026Q2.
#    Workers claim quarters through kernel locks; travel day (heavier) first, then booking.
threads "$THREADS"
pids=()
for w in $(seq 1 "$WORKERS"); do
  ( "$PY" scripts/run_ml.py matrix --horizon travel_day > "$LOGS/matrix_travel_day_w$w.log" 2>&1
    "$PY" scripts/run_ml.py matrix --horizon booking > "$LOGS/matrix_booking_w$w.log" 2>&1 ) &
  pids+=($!)
  sleep 20  # stagger the first data loads
done
wait_all "${pids[@]}"
for h in travel_day booking; do
  n=$(ls results/ml_v2/matrix/$h/*Q?.csv 2>/dev/null | wc -l)
  echo "$h: $n of 30 quarters finished"
done

# 4. Frames, selection rules, final choice (frames with missing quarters are skipped and logged)
for h in travel_day booking; do
  "$PY" scripts/run_ml.py audition --horizon "$h" > "$LOGS/audition_${h}.log" 2>&1 || echo "audition failed for $h"
done
echo "backtest complete"
