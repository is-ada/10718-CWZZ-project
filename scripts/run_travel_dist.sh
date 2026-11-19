#!/usr/bin/env bash
# Travel-day minutes, distribution models (median of a binned multiclass LightGBM) for the MAE evaluation.
# Parallel screening (5 processes per screening quarter, grouped by training window), the best three
# added to the shortlist, trained for every quarter (other candidates reused), then selection on MAE
# (primary) and RMSE. Resumable.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
TLOGS=results/ml_v2/travel_minutes/logs
threads() { export CWZZ_THREADS=$1 OMP_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
wait_all() { local rc=0; for pid in "$@"; do wait "$pid" || rc=1; done; return $rc; }
T="lightgbm distribution trial"
CONFIG_SETS=("$T 00,$T 01,$T 02" "$T 06,$T 09,$T 11" "$T 03,$T 07" "$T 04,$T 05" "$T 08,$T 10")
threads 4
pids=()
for q in 2021Q3 2021Q4; do
  for g in "${!CONFIG_SETS[@]}"; do
    "$PY" scripts/run_travel_minutes.py screen --quarters "$q" --configs "${CONFIG_SETS[$g]}" --tag "dist$g" \
      > "$TLOGS/screen_dist_${q}_$g.log" 2>&1 & pids+=($!)
    sleep 3
  done
done
wait_all "${pids[@]}" || { echo "screening failed"; exit 1; }
"$PY" scripts/run_travel_minutes.py candidates --add-dist 3 > "$TLOGS/candidates_dist.log" 2>&1 || { echo "candidates failed"; exit 1; }
threads 4
pids=()
for w in $(seq 1 10); do
  "$PY" scripts/run_travel_minutes.py matrix > "$TLOGS/matrix_dist_w$w.log" 2>&1 & pids+=($!)
  sleep 10
done
wait_all "${pids[@]}"
for m in mae rmse; do
  "$PY" scripts/run_travel_minutes.py audition --metric "$m" > "$TLOGS/audition_$m.log" 2>&1 || echo "audition $m failed"
done
echo "travel dist complete"
