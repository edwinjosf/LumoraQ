#!/bin/bash
# usage: bash run_noise.sh <config> [shots]   one pinned single-thread shard per core
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 THREADS=1
W=$(getconf _NPROCESSORS_ONLN)
for k in $(seq 0 $((W - 1))); do
  SHARD=$k/$W taskset -c $k python3 step8_noise.py "$1" "${2:-4096}" >> "logs/noise_$1.log" 2>&1 &
done
wait
