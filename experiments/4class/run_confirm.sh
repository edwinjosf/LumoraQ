#!/bin/bash
# usage: bash run_confirm.sh <configs> <seed_from> <seed_to> <logname>
# one pinned single-thread process per core
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 THREADS=1   # THREADS: common.py sets torch threads from it
python3 -c "import step8_confirm as s; [s.features(s.CONFIGS[c][1]) for c in '$1'.split(',')]"
W=$(getconf _NPROCESSORS_ONLN)
for k in $(seq 0 $((W - 1))); do
  taskset -c $k python3 step8_confirm.py "$1" "$2" "$3" "$k/$W" >> "logs/$4.log" 2>&1 &
done
wait
