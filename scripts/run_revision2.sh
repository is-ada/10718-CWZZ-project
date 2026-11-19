#!/usr/bin/env bash
# Second pass (capped effective minutes): travel-day minutes evaluation + booking re-run. Resumable.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
LOGS=results/ml_v2/logs; TLOGS=results/ml_v2/travel_minutes/logs
mkdir -p "$LOGS" "$TLOGS"
threads() { export CWZZ_THREADS=$1 OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
wait_all() { local rc=0; for pid in "$@"; do wait "$pid" || rc=1; done; return $rc; }

threads 10
pids=()
for q in 2021Q3 2021Q4; do
  "$PY" scripts/run_travel_minutes.py screen --quarters "$q" > "$TLOGS/screen_$q.log" 2>&1 & pids+=($!)
  "$PY" scripts/run_ml.py screen --horizon booking --quarters "$q" > "$LOGS/screen_booking_$q.log" 2>&1 & pids+=($!)
done
wait_all "${pids[@]}" || { echo "screening failed"; exit 1; }
"$PY" scripts/run_travel_minutes.py candidates > "$TLOGS/candidates.log" 2>&1 || { echo "tm candidates failed"; exit 1; }
"$PY" scripts/run_ml.py candidates --horizon booking > "$LOGS/candidates_booking.log" 2>&1 || { echo "booking candidates failed"; exit 1; }

threads 5
pids=()
for w in $(seq 1 8); do
  ( "$PY" scripts/run_travel_minutes.py matrix > "$TLOGS/matrix_w$w.log" 2>&1
    "$PY" scripts/run_ml.py matrix --horizon booking > "$LOGS/matrix_booking_w$w.log" 2>&1 ) & pids+=($!)
  sleep 15
done
wait_all "${pids[@]}"
echo "travel minutes: $(ls results/ml_v2/travel_minutes/matrix/*Q?.csv | wc -l)/30; booking: $(ls results/ml_v2/matrix/booking/*Q?.csv | wc -l)/30"
"$PY" scripts/run_travel_minutes.py audition > "$TLOGS/audition.log" 2>&1 || echo "tm audition failed"
"$PY" scripts/run_ml.py audition --horizon booking > "$LOGS/audition_booking.log" 2>&1 || echo "booking audition failed"
threads 16
"$PY" scripts/run_ml.py compliance --horizon booking > "$LOGS/compliance_booking.log" 2>&1 || echo "compliance failed"
echo "revision2 complete"
