#!/bin/sh
# Fine-tuning runs: tune the backbone rate on validation, then 10 test draws. One core per head.
cd "$(dirname "$0")"
export THREADS=1 OMP_NUM_THREADS=1
for k in vqc8 tanh8 fc; do (python3 finetune.py tune $k && python3 finetune.py final $k) & done
wait
