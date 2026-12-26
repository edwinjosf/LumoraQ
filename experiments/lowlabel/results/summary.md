# Low-label heads: result tables

## Primary tests: 5% labels, 20 draws

| Input | Baseline | 8-qubit circuit | Baseline accuracy | Difference (95% CI) | Draws ahead | Holm p |
|---|---|---|---|---|---|---|
| 64 px | Matched dense, 8 units | 82.23 ± 1.17 | 84.45 ± 0.51 | -2.22 (-2.63, -1.80) | 0/20 | 7.6e-06 |
| 64 px | Standard linear head | 82.23 ± 1.17 | 87.67 ± 0.30 | -5.44 (-5.91, -4.94) | 0/20 | 7.6e-06 |
| 224 px | Matched dense, 8 units | 88.95 ± 0.83 | 91.07 ± 0.55 | -2.12 (-2.43, -1.81) | 0/20 | 0.00018 |
| 224 px | Standard linear head | 88.95 ± 0.83 | 92.98 ± 0.31 | -4.03 (-4.45, -3.63) | 0/20 | 0.00018 |

## Test accuracy (%), frozen backbone, 64 px

| Head | Weights | 5% | 10% | 20% | 30% |
|---|---|---|---|---|---|
| Standard linear head | 20,490 | 87.67 ± 0.30 | 89.29 ± 0.31 | 90.45 ± 0.35 | 91.10 ± 0.24 |
| Matched dense, 8 units | 16,570 | 84.45 ± 0.51 | 86.79 ± 0.58 | 88.93 ± 0.45 | 89.86 ± 0.34 |
| No middle block, 8 units | 16,498 | 85.53 ± 0.57 | 87.10 ± 0.57 | 89.39 ± 0.35 | 90.25 ± 0.29 |
| Matched dense, 8 units, ReLU | 16,570 | 84.85 ± 1.10 | 86.49 ± 0.64 | 89.08 ± 0.54 | 89.89 ± 0.38 |
| 8 qubits, no entanglement | 16,570 | 85.52 ± 0.55 | 87.46 ± 0.48 | 89.44 ± 0.38 | 90.34 ± 0.27 |
| 8-qubit circuit | 16,570 | 82.23 ± 1.17 | 84.14 ± 1.31 | 86.69 ± 0.70 | 87.94 ± 0.64 |
| Matched dense, 4 units | 8,290 | 76.00 ± 8.01 | 82.06 ± 0.76 | 85.47 ± 1.12 | 86.13 ± 0.93 |
| 4-qubit circuit | 8,290 | 74.56 ± 7.15 | 81.84 ± 1.47 | 84.67 ± 0.89 | 84.40 ± 3.94 |

8-qubit circuit minus baseline (points, 95% CI):

| Baseline | 5% | 10% | 20% | 30% |
|---|---|---|---|---|
| Standard linear head | -5.44 (-5.91, -4.94) | -5.15 (-5.71, -4.58) | -3.76 (-4.05, -3.47) | -3.16 (-3.43, -2.89) |
| Matched dense, 8 units | -2.22 (-2.63, -1.80) | -2.65 (-3.20, -2.09) | -2.25 (-2.51, -1.99) | -1.92 (-2.23, -1.61) |

Generalization gap at 5% (accuracy on labelled images minus test):

| Head | Labelled | Test | Gap |
|---|---|---|---|
| Standard linear head | 100.00 | 87.67 | 12.33 |
| Matched dense, 8 units | 99.88 | 84.45 | 15.43 |
| No middle block, 8 units | 99.98 | 85.53 | 14.45 |
| Matched dense, 8 units, ReLU | 99.98 | 84.85 | 15.14 |
| 8 qubits, no entanglement | 99.82 | 85.52 | 14.30 |
| 8-qubit circuit | 99.98 | 82.23 | 17.75 |
| Matched dense, 4 units | 92.27 | 76.00 | 16.27 |
| 4-qubit circuit | 92.73 | 74.56 | 18.17 |

## Test accuracy (%), frozen backbone, 224 px

| Head | Weights | 5% | 10% | 20% | 30% |
|---|---|---|---|---|---|
| Standard linear head | 20,490 | 92.98 ± 0.31 | 94.14 ± 0.21 | 95.08 ± 0.27 | 95.40 ± 0.20 |
| Matched dense, 8 units | 16,570 | 91.07 ± 0.55 | 92.44 ± 0.41 | 94.16 ± 0.29 | 94.59 ± 0.22 |
| No middle block, 8 units | 16,498 | 91.94 ± 0.42 | 93.27 ± 0.39 | 94.50 ± 0.28 | 95.16 ± 0.17 |
| Matched dense, 8 units, ReLU | 16,570 | 91.14 ± 0.57 | 92.67 ± 0.43 | 94.30 ± 0.31 | 95.08 ± 0.28 |
| 8 qubits, no entanglement | 16,570 | 91.46 ± 0.29 | 92.91 ± 0.35 | 94.58 ± 0.28 | 94.97 ± 0.25 |
| 8-qubit circuit | 16,570 | 88.95 ± 0.83 | 90.82 ± 0.81 | 92.66 ± 0.76 | 93.76 ± 0.62 |
| Matched dense, 4 units | 8,290 | 84.75 ± 3.90 | 85.27 ± 5.93 | 91.15 ± 0.49 | 92.30 ± 0.45 |
| 4-qubit circuit | 8,290 | 85.49 ± 1.60 | 88.65 ± 1.26 | 90.49 ± 0.77 | 91.83 ± 0.51 |

8-qubit circuit minus baseline (points, 95% CI):

| Baseline | 5% | 10% | 20% | 30% |
|---|---|---|---|---|
| Standard linear head | -4.03 (-4.45, -3.63) | -3.31 (-3.67, -2.94) | -2.41 (-2.77, -2.06) | -1.64 (-1.89, -1.40) |
| Matched dense, 8 units | -2.12 (-2.43, -1.81) | -1.62 (-1.96, -1.27) | -1.49 (-1.86, -1.12) | -0.83 (-1.06, -0.60) |

Generalization gap at 5% (accuracy on labelled images minus test):

| Head | Labelled | Test | Gap |
|---|---|---|---|
| Standard linear head | 100.00 | 92.98 | 7.02 |
| Matched dense, 8 units | 99.98 | 91.07 | 8.91 |
| No middle block, 8 units | 99.99 | 91.94 | 8.05 |
| Matched dense, 8 units, ReLU | 100.00 | 91.14 | 8.86 |
| 8 qubits, no entanglement | 99.98 | 91.46 | 8.52 |
| 8-qubit circuit | 99.99 | 88.95 | 11.04 |
| Matched dense, 4 units | 95.54 | 84.75 | 10.79 |
| 4-qubit circuit | 99.87 | 85.49 | 14.38 |

## Other settings at 5% labels

| Head | 64 px | 224 px | 224 px, other weights | 64 px, one untuned recipe | 224 px, one untuned recipe |
|---|---|---|---|---|---|
| Standard linear head | 87.67 ± 0.30 | 92.98 ± 0.31 | 91.44 ± 0.19 | 87.64 ± 0.30 | 92.99 ± 0.31 |
| Matched dense, 8 units | 84.45 ± 0.51 | 91.07 ± 0.55 | 89.04 ± 0.41 | 78.38 ± 1.44 | 87.10 ± 1.30 |
| No middle block, 8 units | 85.53 ± 0.57 | 91.94 ± 0.42 | 89.95 ± 0.50 | 78.51 ± 1.21 | 87.87 ± 0.84 |
| Matched dense, 8 units, ReLU | 84.85 ± 1.10 | 91.14 ± 0.57 | 88.98 ± 0.59 | 79.97 ± 1.71 | 87.94 ± 1.04 |
| 8 qubits, no entanglement | 85.52 ± 0.55 | 91.46 ± 0.29 | 90.05 ± 0.58 | 80.06 ± 1.42 | 89.05 ± 0.62 |
| 8-qubit circuit | 82.23 ± 1.17 | 88.95 ± 0.83 | 86.42 ± 1.34 | 67.55 ± 4.90 | 75.35 ± 6.40 |
| Matched dense, 4 units | 76.00 ± 8.01 | 84.75 ± 3.90 | 82.04 ± 3.98 | 60.12 ± 7.62 | 67.99 ± 7.30 |
| 4-qubit circuit | 74.56 ± 7.15 | 85.49 ± 1.60 | 84.22 ± 1.40 | 62.21 ± 4.87 | 69.40 ± 7.81 |
| 8 qubits, basic entangler | 76.32 ± 2.96 | 84.59 ± 4.16 | - | - | - |
| 8 qubits, data re-uploading | 79.05 ± 2.36 | 83.02 ± 2.53 | - | - | - |

## Could three seeds show the reported gain by chance?

Share of all 1,140 three-draw subsets of our 20 draws in which the circuit leads by at least the reported gain.

| Setting | Circuit | Baseline | Labels | Mean difference, 20 draws | Largest three-draw lead | Lead > 0 | Lead ≥ reported gain |
|---|---|---|---|---|---|---|---|
| 64 px | 8-qubit circuit | Standard linear head | 5% | -5.44 | -3.52 | 0.0% | 0.0% (≥ 4.3) |
| 64 px | 8-qubit circuit | Standard linear head | 10% | -5.15 | -3.36 | 0.0% | 0.0% (≥ 2.3) |
| 64 px | 8-qubit circuit | Matched dense, 8 units | 5% | -2.22 | -0.97 | 0.0% | 0.0% (≥ 4.3) |
| 64 px | 8-qubit circuit | Matched dense, 8 units | 10% | -2.65 | -0.69 | 0.0% | 0.0% (≥ 2.3) |
| 64 px | 4-qubit circuit | Standard linear head | 5% | -13.11 | -7.09 | 0.0% | 0.0% (≥ 4.3) |
| 64 px | 4-qubit circuit | Standard linear head | 10% | -7.45 | -5.65 | 0.0% | 0.0% (≥ 2.3) |
| 64 px | 4-qubit circuit | Matched dense, 4 units | 5% | -1.44 | +17.86 | 31.3% | 20.3% (≥ 4.3) |
| 64 px | 4-qubit circuit | Matched dense, 4 units | 10% | -0.22 | +1.68 | 49.6% | 0.0% (≥ 2.3) |
| 64 px | 8 qubits, no entanglement | Matched dense, 8 units | 5% | +1.07 | +2.01 | 100.0% | 0.0% (≥ 4.3) |
| 64 px | 8 qubits, no entanglement | Matched dense, 8 units | 10% | +0.67 | +1.60 | 99.6% | 0.0% (≥ 2.3) |
| 224 px | 8-qubit circuit | Standard linear head | 5% | -4.03 | -2.65 | 0.0% | 0.0% (≥ 4.3) |
| 224 px | 8-qubit circuit | Standard linear head | 10% | -3.31 | -2.05 | 0.0% | 0.0% (≥ 2.3) |
| 224 px | 8-qubit circuit | Matched dense, 8 units | 5% | -2.12 | -1.05 | 0.0% | 0.0% (≥ 4.3) |
| 224 px | 8-qubit circuit | Matched dense, 8 units | 10% | -1.62 | -0.52 | 0.0% | 0.0% (≥ 2.3) |
| 224 px | 4-qubit circuit | Standard linear head | 5% | -7.49 | -4.91 | 0.0% | 0.0% (≥ 4.3) |
| 224 px | 4-qubit circuit | Standard linear head | 10% | -5.49 | -4.16 | 0.0% | 0.0% (≥ 2.3) |
| 224 px | 4-qubit circuit | Matched dense, 4 units | 5% | +0.75 | +8.62 | 56.1% | 6.8% (≥ 4.3) |
| 224 px | 4-qubit circuit | Matched dense, 4 units | 10% | +3.38 | +15.08 | 79.8% | 55.1% (≥ 2.3) |
| 224 px | 8 qubits, no entanglement | Matched dense, 8 units | 5% | +0.39 | +1.11 | 94.6% | 0.0% (≥ 4.3) |
| 224 px | 8 qubits, no entanglement | Matched dense, 8 units | 10% | +0.47 | +1.05 | 99.6% | 0.0% (≥ 2.3) |
| 224 px, other weights | 8-qubit circuit | Standard linear head | 5% | -5.02 | -3.40 | 0.0% | 0.0% (≥ 4.3) |
| 224 px, other weights | 8-qubit circuit | Matched dense, 8 units | 5% | -2.63 | -1.10 | 0.0% | 0.0% (≥ 4.3) |
| 224 px, other weights | 4-qubit circuit | Standard linear head | 5% | -7.22 | -5.68 | 0.0% | 0.0% (≥ 4.3) |
| 224 px, other weights | 4-qubit circuit | Matched dense, 4 units | 5% | +2.19 | +9.61 | 82.0% | 18.7% (≥ 4.3) |
| 224 px, other weights | 8 qubits, no entanglement | Matched dense, 8 units | 5% | +1.01 | +1.67 | 99.7% | 0.0% (≥ 4.3) |
| 64 px, one untuned recipe | 8-qubit circuit | Standard linear head | 5% | -20.09 | -13.98 | 0.0% | 0.0% (≥ 4.3) |
| 64 px, one untuned recipe | 8-qubit circuit | Matched dense, 8 units | 5% | -10.83 | -4.53 | 0.0% | 0.0% (≥ 4.3) |
| 64 px, one untuned recipe | 4-qubit circuit | Standard linear head | 5% | -25.43 | -17.33 | 0.0% | 0.0% (≥ 4.3) |
| 64 px, one untuned recipe | 4-qubit circuit | Matched dense, 4 units | 5% | +2.09 | +13.42 | 70.4% | 32.5% (≥ 4.3) |
| 64 px, one untuned recipe | 8 qubits, no entanglement | Matched dense, 8 units | 5% | +1.68 | +4.68 | 95.6% | 0.5% (≥ 4.3) |
| 224 px, one untuned recipe | 8-qubit circuit | Standard linear head | 5% | -17.63 | -9.93 | 0.0% | 0.0% (≥ 4.3) |
| 224 px, one untuned recipe | 8-qubit circuit | Matched dense, 8 units | 5% | -11.74 | -4.74 | 0.0% | 0.0% (≥ 4.3) |
| 224 px, one untuned recipe | 4-qubit circuit | Standard linear head | 5% | -23.58 | -11.89 | 0.0% | 0.0% (≥ 4.3) |
| 224 px, one untuned recipe | 4-qubit circuit | Matched dense, 4 units | 5% | +1.41 | +18.07 | 59.8% | 33.7% (≥ 4.3) |
| 224 px, one untuned recipe | 8 qubits, no entanglement | Matched dense, 8 units | 5% | +1.95 | +4.33 | 100.0% | 0.1% (≥ 4.3) |

## Whole backbone fine-tuned, 5% labels, 64 px, 10 draws

| Head | Test accuracy | 8-qubit circuit minus this head (95% CI) |
|---|---|---|
| Standard linear head | 93.36 ± 0.66 | -1.06 (-1.39, -0.72) |
| Matched dense, 8 units | 92.85 ± 0.29 | -0.55 (-1.02, -0.14) |
| 8-qubit circuit | 92.30 ± 0.73 | - |
