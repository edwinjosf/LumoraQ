#!/usr/bin/env bash
# Runs every (bands, seed, model) job of the re-creation with N parallel workers.
# Each worker claims a job by creating a lock directory, so workers never repeat a job and the
# script can be restarted at any time (finished jobs have a results/*.json and are skipped).
# usage: bash run_all.sh [workers=2] [threads_per_worker=4] [epochs=50]
# BANDS, SEEDS, MODELS and PYTHON can be set to run a part, e.g. SEEDS="3 4" MODELS="q_realamp c_match" bash run_all.sh 6 1
cd "$(dirname "$0")"
W=${1:-2}; T=${2:-4}; E=${3:-50}
mkdir -p logs results locks
JOBS=()
for bands in ${BANDS:-ms rgb}; do
  for seed in ${SEEDS:-0 1 2}; do
    for m in ${MODELS:-q_realamp c_match q_bell q_noent c_v1 c_v2}; do JOBS+=("$bands $seed $m"); done
  done
done
worker() {
  for job in "${JOBS[@]}"; do
    set -- $job
    [ -f "results/${1}_${3}_e${E}_s${2}.json" ] && continue
    mkdir "locks/${1}_${3}_s${2}" 2>/dev/null || continue
    THREADS=$T ${PYTHON:-python} recreate.py "$1" "$E" "$2" "$3" >> "logs/${1}_${3}_s${2}.log" 2>&1
    rmdir "locks/${1}_${3}_s${2}"
  done
}
for i in $(seq 1 "$W"); do worker & sleep 5; done
wait
echo ALL DONE
