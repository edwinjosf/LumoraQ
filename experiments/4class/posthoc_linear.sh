#!/bin/bash
# Post-hoc check (decided AFTER seeing test results, so labelled as such in the report):
# the median subset's val-best VQC used the 'direct' qubit readout, which collapsed on
# some seeds. Re-run it with the best 'linear'-readout config instead.
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
while [ ! -f logs/done.flag ]; do sleep 30; done
READOUT=linear THREADS=4 python3 -W ignore step3_final.py median frozen quantum 0 1 2 3 4 > logs/step3_median_frozen_quantum_linear.log 2>&1
READOUT=linear THREADS=4 python3 -W ignore step3_final.py median finetune quantum 0 1 2 > logs/step3_median_finetune_quantum_linear.log 2>&1
echo DONE > logs/posthoc.flag
