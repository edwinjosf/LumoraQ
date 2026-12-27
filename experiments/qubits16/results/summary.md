## Test accuracy (%), mean ± standard deviation over 10 seeds

| Middle block | Weights in the block | 4 wide | 8 wide | 16 wide |
|---|---|---|---|---|
| Circuit, CZ ring | 8 / 16 / 32 | 94.44 ± 0.27 | 96.16 ± 0.14 | 96.23 ± 0.16 |
| Circuit, CNOT ring | 8 / 16 / 32 | 91.35 ± 1.20 | 94.97 ± 0.31 | 95.65 ± 0.25 |
| Circuit without entanglement | 8 / 16 / 32 | 94.71 ± 0.19 | 96.18 ± 0.16 | 96.24 ± 0.13 |
| Classical block, same size | 8 / 16 / 32 | 94.54 ± 0.29 | 96.07 ± 0.21 | 96.20 ± 0.11 |
| Classical dense layer | 20 / 72 / 272 | 94.59 ± 0.22 | 96.15 ± 0.20 | 96.23 ± 0.20 |
| No middle block | 0 / 0 / 0 | 94.49 ± 0.40 | 96.14 ± 0.18 | 96.21 ± 0.21 |

Linear layer on all 256 features: 96.19 ± 0.15

## Pre-registered tests

| Comparison | Difference in points (95% CI) | Seeds ahead | Holm-corrected p |
|---|---|---|---|
| Circuit, CZ ring, 16 minus Circuit, CZ ring, 8 | +0.07 (-0.06, +0.20) | 6/10 | 0.95 |
| Circuit, CZ ring, 16 minus Classical block, same size, 16 | +0.03 (-0.04, +0.12) | 7/10 | 0.95 |
| Circuit, CZ ring, 16 minus No middle block, 16 | +0.03 (-0.12, +0.19) | 4/10 | 1 |

## Other comparisons (uncorrected p)

| Comparison | Difference in points (95% CI) | Seeds ahead | p |
|---|---|---|---|
| Circuit, CZ ring, 16 minus Circuit, CNOT ring, 16 | +0.58 (+0.41, +0.75) | 10/10 | 0.002 |
| Circuit, CZ ring, 16 minus Circuit without entanglement, 16 | -0.01 (-0.10, +0.08) | 5/10 | 0.61 |
| Circuit, CZ ring, 16 minus Classical dense layer, 16 | +0.00 (-0.12, +0.13) | 5/10 | 0.95 |
| Circuit, CZ ring, 16 minus Linear layer on all 256 features | +0.04 (-0.08, +0.18) | 5/10 | 0.72 |
| Circuit, CZ ring, 8 minus Circuit, CZ ring, 4 | +1.72 (+1.52, +1.92) | 10/10 | 0.002 |
| Circuit, CNOT ring, 8 minus Circuit, CNOT ring, 4 | +3.62 (+2.94, +4.28) | 10/10 | 0.002 |
| Circuit, CNOT ring, 16 minus Circuit, CNOT ring, 8 | +0.68 (+0.47, +0.87) | 9/10 | 0.0039 |
| No middle block, 8 minus No middle block, 4 | +1.65 (+1.45, +1.93) | 10/10 | 0.002 |
| No middle block, 16 minus No middle block, 8 | +0.06 (-0.08, +0.20) | 6/10 | 0.37 |
| Circuit, CZ ring, 8 minus No middle block, 8 | +0.02 (-0.06, +0.09) | 5/10 | 0.48 |
| Circuit, CZ ring, 8 minus Classical block, same size, 8 | +0.09 (-0.02, +0.20) | 7/10 | 0.2 |
| Circuit, CZ ring, 4 minus No middle block, 4 | -0.06 (-0.28, +0.18) | 5/10 | 0.62 |
| Circuit, CZ ring, 4 minus Classical block, same size, 4 | -0.10 (-0.34, +0.16) | 3/10 | 0.43 |

## Tuning: best mean validation accuracy (%) for each encoding, 3 tuning seeds

| Middle block | Width | [-1, 1] | [-pi/2, pi/2] | [0, pi] | Chosen settings |
|---|---|---|---|---|---|
| Circuit, CZ ring | 4 | 88.82 | 92.54 | 94.99 | lr 0.03, shift, small start |
| Circuit, CZ ring | 8 | 94.80 | 95.78 | 96.52 | lr 0.03, shift, small start |
| Circuit, CZ ring | 16 | 96.29 | 96.58 | 96.76 | lr 0.03, shift, uniform start |
| Circuit, CNOT ring | 4 | 92.24 | 92.91 | 92.34 | lr 0.03, half, uniform start |
| Circuit, CNOT ring | 8 | 94.10 | 95.33 | 94.18 | lr 0.03, half, small start |
| Circuit, CNOT ring | 16 | 95.62 | 95.93 | 94.32 | lr 0.03, half, small start |
| Circuit without entanglement | 4 | 89.65 | 92.16 | 94.99 | lr 0.03, shift, uniform start |
| Circuit without entanglement | 8 | 94.89 | 95.71 | 96.53 | lr 0.03, shift, small start |
| Circuit without entanglement | 16 | 96.19 | 96.57 | 96.63 | lr 0.03, shift, uniform start |
| Classical block, same size | 4 | 95.03 | 95.02 | 94.87 | lr 0.03, unit |
| Classical block, same size | 8 | 96.39 | 96.39 | 96.33 | lr 0.03, unit |
| Classical block, same size | 16 | 96.63 | 96.67 | 96.59 | lr 0.01, half |
| Classical dense layer | 4 | 95.14 | 95.09 | 94.69 | lr 0.03, unit |
| Classical dense layer | 8 | 96.58 | 96.49 | 96.42 | lr 0.03, unit |
| Classical dense layer | 16 | 96.58 | 96.64 | 96.63 | lr 0.01, half |
| No middle block | 4 | 95.12 | 95.06 | 95.26 | lr 0.03, shift |
| No middle block | 8 | 96.51 | 96.58 | 96.50 | lr 0.03, half |
| No middle block | 16 | 96.57 | 96.63 | 96.66 | lr 0.01, shift |
