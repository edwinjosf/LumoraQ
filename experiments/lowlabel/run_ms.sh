#!/bin/sh
# Test runs of the 13-band study, in the order fixed by PREREGISTRATION_MS.md. Finished cells are skipped.
cd "$(dirname "$0")"
export THREADS=1 OMP_NUM_THREADS=1
Q=q8-strong-2-bn@100
python3 -c "from ms_run import *; P=Pipeline(); _,va,te=split_indices(P.y_np); P.cached('val',va); P.cached('test',te)"
{
  for s in 0 1 2 3 4 5 6 7 8 9; do
    echo "0.05 full512,relu8,relu8@10,q8-ry-1-bn,$Q,q8-noent-2-bn@100,none8,q4-strong-2-bn@100 $s"; done
  for s in 0 1 2 3 4; do echo "0.1 full512,relu8,relu8@10,q8-ry-1-bn,$Q $s"; done
  for p in 0.3 0.2; do for s in 0 1 2; do echo "$p full512,relu8@10,$Q $s"; done; done
} | xargs -P 4 -L 1 python3 ms_run.py test
