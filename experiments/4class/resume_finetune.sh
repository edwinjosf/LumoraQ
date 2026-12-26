#!/bin/bash
# Resume only the fine-tune stage (used after the sandbox restarted mid-run).
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
for s in easy median hard; do
  for m in quantum cnn classical8; do
    [ -f results/final_${s}_finetune_$m.json ] && continue
    THREADS=4 python3 -W ignore step3_final.py $s finetune $m 0 1 2 > logs/step3_${s}_finetune_$m.log 2>&1
  done
done
echo ALLDONE > logs/done.flag
