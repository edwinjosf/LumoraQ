#!/bin/sh
# Test-split runs, in the order fixed by PREREGISTRATION.md. Finished cells are skipped.
cd "$(dirname "$0")"
export THREADS=1 OMP_NUM_THREADS=1
MAIN="vqc8 noent8 vqc4 tanh8 tanh4 none8 relu8 fc"
{
  for f in he_64 he_224; do for k in $MAIN basic8 reup8; do echo "$f $k 0.05"; done; done
  for k in $MAIN; do echo "rsb_224 $k 0.05"; done
  for f in he_64 he_224; do for k in $MAIN; do echo "$f $k 0.05 shared"; done; done
  for p in 0.1 0.2 0.3; do for f in he_64 he_224; do for k in $MAIN; do echo "$f $k $p"; done; done; done
} | xargs -P 4 -L 1 python3 run_final.py
