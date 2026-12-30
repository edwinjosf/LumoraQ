## Test accuracy (%), mean ± standard deviation over 10 seeds

| Middle block | Weights in the block | 4 wide | 8 wide | 16 wide |
|---|---|---|---|---|
| Circuit, CZ ring | 8 / 16 / 32 | 50.87 ± 0.61 | 67.60 ± 0.34 | 74.37 ± 0.39 |
| Circuit, CNOT ring | 8 / 16 / 32 | 44.15 ± 2.79 | 53.76 ± 4.95 | 65.19 ± 0.65 |
| Circuit without entanglement | 8 / 16 / 32 | 50.98 ± 0.54 | 67.28 ± 0.53 | 74.34 ± 0.24 |
| Classical block, same size | 8 / 16 / 32 | 50.78 ± 0.74 | 67.26 ± 0.48 | 74.41 ± 0.46 |
| Classical dense layer | 20 / 72 / 272 | 50.55 ± 0.65 | 66.81 ± 0.54 | 73.97 ± 0.43 |
| No middle block | 0 / 0 / 0 | 51.29 ± 0.67 | 67.67 ± 0.34 | 74.26 ± 0.33 |

Linear layer on all 256 features: 76.87 ± 0.19

## Pre-registered tests

| Comparison | Difference in points (95% CI) | Seeds ahead | Holm-corrected p |
|---|---|---|---|
| Circuit, CZ ring, 16 minus Circuit, CZ ring, 8 | +6.77 (+6.49, +7.04) | 10/10 | 0.0059 |
| Circuit, CZ ring, 16 minus Classical block, same size, 16 | -0.03 (-0.37, +0.35) | 3/10 | 0.95 |
| Circuit, CZ ring, 16 minus No middle block, 16 | +0.11 (-0.22, +0.46) | 4/10 | 0.95 |

## Other comparisons (uncorrected p)

| Comparison | Difference in points (95% CI) | Seeds ahead | p |
|---|---|---|---|
| Circuit, CZ ring, 16 minus Circuit, CNOT ring, 16 | +9.18 (+8.71, +9.67) | 10/10 | 0.002 |
| Circuit, CZ ring, 16 minus Circuit without entanglement, 16 | +0.03 (-0.20, +0.29) | 4/10 | 0.87 |
| Circuit, CZ ring, 16 minus Classical dense layer, 16 | +0.40 (-0.00, +0.76) | 7/10 | 0.064 |
| Circuit, CZ ring, 16 minus Linear layer on all 256 features | -2.49 (-2.76, -2.22) | 0/10 | 0.002 |
| Circuit, CZ ring, 8 minus Circuit, CZ ring, 4 | +16.74 (+16.28, +17.12) | 10/10 | 0.002 |
| Circuit, CNOT ring, 8 minus Circuit, CNOT ring, 4 | +9.61 (+5.72, +12.85) | 9/10 | 0.0059 |
| Circuit, CNOT ring, 16 minus Circuit, CNOT ring, 8 | +11.43 (+9.07, +14.87) | 10/10 | 0.002 |
| No middle block, 8 minus No middle block, 4 | +16.37 (+16.08, +16.68) | 10/10 | 0.002 |
| No middle block, 16 minus No middle block, 8 | +6.60 (+6.32, +6.88) | 10/10 | 0.002 |
| Circuit, CZ ring, 8 minus No middle block, 8 | -0.06 (-0.28, +0.18) | 3/10 | 0.8 |
| Circuit, CZ ring, 8 minus Classical block, same size, 8 | +0.35 (+0.13, +0.59) | 8/10 | 0.027 |
| Circuit, CZ ring, 4 minus No middle block, 4 | -0.42 (-0.91, +0.12) | 3/10 | 0.19 |
| Circuit, CZ ring, 4 minus Classical block, same size, 4 | +0.09 (-0.29, +0.47) | 7/10 | 0.56 |

## Tuning: best mean validation accuracy (%) for each encoding, 3 tuning seeds

| Middle block | Width | [-1, 1] | [-pi/2, pi/2] | [0, pi] | Chosen settings |
|---|---|---|---|---|---|
| Circuit, CZ ring | 4 | 39.86 | 50.25 | 52.08 | lr 0.3, shift, small start |
| Circuit, CZ ring | 8 | 60.39 | 66.42 | 69.47 | lr 0.3, shift, uniform start |
| Circuit, CZ ring | 16 | 72.23 | 75.15 | 76.45 | lr 0.3, shift, uniform start |
| Circuit, CNOT ring | 4 | 48.86 | 49.39 | 39.29 | lr 0.3, half, uniform start |
| Circuit, CNOT ring | 8 | 57.52 | 59.70 | 46.93 | lr 0.3, half, uniform start |
| Circuit, CNOT ring | 16 | 66.22 | 66.20 | 52.96 | lr 0.3, unit, small start |
| Circuit without entanglement | 4 | 36.69 | 48.17 | 52.34 | lr 0.3, shift, small start |
| Circuit without entanglement | 8 | 60.08 | 66.40 | 69.20 | lr 0.3, shift, small start |
| Circuit without entanglement | 16 | 72.04 | 75.44 | 76.39 | lr 0.3, shift, uniform start |
| Classical block, same size | 4 | 51.89 | 51.89 | 50.50 | lr 0.3, unit |
| Classical block, same size | 8 | 68.65 | 68.92 | 68.08 | lr 0.3, half |
| Classical block, same size | 16 | 76.66 | 76.76 | 75.98 | lr 0.3, half |
| Classical dense layer | 4 | 51.43 | 51.53 | 50.76 | lr 0.3, half |
| Classical dense layer | 8 | 68.76 | 68.54 | 68.56 | lr 0.3, unit |
| Classical dense layer | 16 | 76.13 | 76.15 | 75.31 | lr 0.1, half |
| No middle block | 4 | 51.64 | 52.44 | 51.10 | lr 0.3, half |
| No middle block | 8 | 69.02 | 69.30 | 69.06 | lr 0.3, half |
| No middle block | 16 | 76.92 | 76.90 | 76.41 | lr 0.3, unit |

Gain from 8 to 16 with the CZ circuit, minus the same gain with no middle block: +0.17 (-0.29, +0.63), positive in 6/10 seeds. Descriptive.
