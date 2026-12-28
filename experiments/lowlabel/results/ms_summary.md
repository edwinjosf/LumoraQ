# 13-band runs: result tables

## Primary tests, 5% labels

| Recipe | Baseline | 8-qubit | Baseline accuracy | Difference (95% CI) | Draws ahead | Holm p | Paper |
|---|---|---|---|---|---|---|---|
| stated | Two-layer classical head | 74.16 ± 7.73 | 89.77 ± 0.73 | -15.60 (-20.33, -10.78) | 0/10 | 0.0078 | +4.3 |
| stated | Matched classical head | 74.16 ± 7.73 | 72.86 ± 20.59 | +1.30 (-11.37, +16.74) | 4/10 | 0.85 | +2.4 |
| suits the circuit | Two-layer classical head | 88.60 ± 0.42 | 89.77 ± 0.73 | -1.17 (-1.70, -0.73) | 0/10 | 0.0078 | +4.3 |
| suits the circuit | Matched classical head, 10x rate | 88.60 ± 0.42 | 88.93 ± 0.78 | -0.33 (-0.70, +0.05) | 3/10 | 0.27 | +2.4 |

## Test accuracy (%)

| Head | 5% | 10% | 20% | 30% |
|---|---|---|---|---|
| Two-layer classical head | 89.77 ± 0.73 (n=10) | 91.93 (n=1) | - | - |
| Matched classical head | 72.86 ± 20.59 (n=10) | 73.56 (n=1) | - | - |
| Matched classical head, 10x rate | 88.93 ± 0.78 (n=10) | 91.75 (n=1) | - | - |
| 8-qubit head, stated recipe | 74.16 ± 7.73 (n=10) | 79.98 (n=1) | - | - |
| 8-qubit head, 100x rate | 88.60 ± 0.42 (n=10) | 90.91 (n=1) | - | - |
| 8 qubits, no entanglement, 100x rate | 89.06 ± 0.37 (n=10) | - | - | - |
| No middle block | 87.66 ± 5.19 (n=10) | - | - | - |
| 4-qubit head, 100x rate | 84.41 ± 3.65 (n=10) | - | - | - |

## Generalization gap (points), as the paper defines it

| Head | 5% | 10% | 20% | 30% |
|---|---|---|---|---|
| Two-layer classical head | 9.81 ± 0.71 | 7.92 | - | - |
| Matched classical head | 7.01 ± 2.77 | 5.54 | - | - |
| Matched classical head, 10x rate | 10.23 ± 0.52 | 7.98 | - | - |
| 8-qubit head, stated recipe | 7.15 ± 1.61 | 6.00 | - | - |
| 8-qubit head, 100x rate | 9.99 ± 0.64 | 7.87 | - | - |
| 8 qubits, no entanglement, 100x rate | 10.46 ± 0.47 | - | - | - |
| No middle block | 9.88 ± 1.25 | - | - | - |
| 4-qubit head, 100x rate | 10.04 ± 1.88 | - | - | - |

## Best epoch

| Head | 5% | 10% | 20% | 30% |
|---|---|---|---|---|
| Two-layer classical head | 31.30 ± 9.21 | 25.00 | - | - |
| Matched classical head | 35.10 ± 15.57 | 36.00 | - | - |
| Matched classical head, 10x rate | 38.00 ± 10.59 | 47.00 | - | - |
| 8-qubit head, stated recipe | 47.10 ± 4.23 | 49.00 | - | - |
| 8-qubit head, 100x rate | 37.90 ± 9.83 | 26.00 | - | - |
| 8 qubits, no entanglement, 100x rate | 39.00 ± 10.58 | - | - | - |
| No middle block | 41.80 ± 9.31 | - | - | - |
| 4-qubit head, 100x rate | 42.40 ± 7.49 | - | - | - |

## 8-qubit head (100x rate) minus classical, by label fraction

| Baseline | 5% | 10% | 20% | 30% |
|---|---|---|---|---|
| Two-layer classical head | -1.17 (range -3.14 to -0.10) | -1.01 (range -1.01 to -1.01) | - | - |
| Matched classical head, 10x rate | -0.33 (range -1.28 to +0.84) | -0.84 (range -0.84 to -0.84) | - | - |
