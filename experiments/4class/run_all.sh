#!/bin/bash
# Full pipeline after step 1. Runs from experiments/4class/.
set -e
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
while pgrep -f step1_backbone.py >/dev/null; do sleep 30; done
# step 2: one process per subset, 1-2 threads each
for s in easy median hard; do
  THREADS=1 python3 -W ignore step2_sweep.py $s > logs/step2_$s.log 2>&1 &
done
wait
# step 3a: frozen, 5 seeds, quantum + classical8, all subsets (cheap)
for s in easy median hard; do
  for m in quantum classical8; do
    THREADS=1 python3 -W ignore step3_final.py $s frozen $m 0 1 2 3 4 > logs/step3_${s}_frozen_$m.log 2>&1 &
  done
done
wait
# step 3b: fine-tuned end-to-end (expensive): quantum, classical8, cnn; 3 seeds
for s in easy median hard; do
  for m in quantum cnn classical8; do
    [ -f results/final_${s}_finetune_$m.json ] && continue
    THREADS=4 python3 -W ignore step3_final.py $s finetune $m 0 1 2 > logs/step3_${s}_finetune_$m.log 2>&1
  done
done
echo ALLDONE > logs/done.flag
