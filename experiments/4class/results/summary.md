# 4-class results (held-out test, mean ± std over seeds)

10-class StrongCNN on the same clean split: test 0.9578

- **easy**: Forest, Highway, Residential, SeaLake
- **median**: Forest, HerbaceousVegetation, Highway, Pasture
- **hard**: AnnualCrop, HerbaceousVegetation, Pasture, PermanentCrop

| model | easy | median | hard |
|---|---|---|---|
| 8-qubit VQC head, frozen backbone | 99.63 ± 0.03 (n=5) | 92.55 ± 12.18 (n=5) | 95.39 ± 0.29 (n=5) |
| classical 8-unit head, frozen backbone | 99.65 ± 0.05 (n=5) | 98.72 ± 0.12 (n=5) | 95.83 ± 0.16 (n=5) |
| 8-qubit VQC head, fine-tuned end-to-end | 99.63 ± 0.05 (n=3) | 80.40 ± 12.90 (n=3) | 95.75 ± 0.29 (n=3) |
| classical 8-unit head, fine-tuned end-to-end | 99.75 ± 0.07 (n=3) | 98.84 ± 0.16 (n=3) | 96.28 ± 0.27 (n=3) |
| StrongCNN (Linear head), fine-tuned end-to-end | 99.61 ± 0.03 (n=3) | 98.58 ± 0.35 (n=3) | 95.60 ± 0.21 (n=3) |

## Post-hoc (decided after seeing test results): median subset, VQC restricted to linear readout

- frozen: 98.54 ± 0.18 (n=5), ansatz=basic, layers=4, per-seed 98.35, 98.67, 98.54, 98.35, 98.79
- finetune: 98.20 ± 0.16 (n=3), ansatz=basic, layers=4, per-seed 98.16, 98.41, 98.03

## Best quantum configs (chosen on validation)

- easy: ansatz=basic, layers=6, readout=direct, val=0.9988 (worst of 18 configs: 0.9959)
- median: ansatz=basic, layers=2, readout=direct, val=0.9886 (worst of 18 configs: 0.9784)
- hard: ansatz=basic, layers=6, readout=linear, val=0.9638 (worst of 18 configs: 0.9467)
