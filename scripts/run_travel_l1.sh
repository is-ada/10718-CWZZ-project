#!/usr/bin/env bash
# Travel-day minutes, absolute-error (MAE) evaluation: screen the L1 random trials, add the best two to
# the shortlist, train them for every quarter (other candidates are reused), then select on MAE
# (primary) and RMSE (sensitivity). Run after scripts/run_revision2.sh. Resumable.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
TLOGS=results/ml_v2/travel_minutes/logs
mkdir -p "$TLOGS"
threads() { export CWZZ_THREADS=$1 OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
wait_all() { local rc=0; for pid in "$@"; do wait "$pid" || rc=1; done; return $rc; }
threads 18
pids=()
for q in 2021Q3 2021Q4; do
  "$PY" scripts/run_travel_minutes.py screen --quarters "$q" > "$TLOGS/screen_l1_$q.log" 2>&1 & pids+=($!)
done
wait_all "${pids[@]}" || { echo "screening failed"; exit 1; }
"$PY" scripts/run_travel_minutes.py candidates --add-l1 2 > "$TLOGS/candidates_l1.log" 2>&1 || { echo "candidates failed"; exit 1; }
threads 5
pids=()
for w in $(seq 1 8); do
  "$PY" scripts/run_travel_minutes.py matrix > "$TLOGS/matrix_l1_w$w.log" 2>&1 & pids+=($!)
  sleep 10
done
wait_all "${pids[@]}"
for m in mae rmse; do
  "$PY" scripts/run_travel_minutes.py audition --metric "$m" > "$TLOGS/audition_$m.log" 2>&1 || echo "audition $m failed"
done
echo "travel L1 complete"
