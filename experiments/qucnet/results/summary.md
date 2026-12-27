## Main runs

| Model | Weights | Seeds | Test accuracy, last epoch (%) | Best epoch picked on the test images (%) |
|---|---|---|---|---|
| QuCNet circuits | 78,106 | 10 | 96.91 ± 0.26 | 97.03 ± 0.25 |
| Classical block, same size | 78,106 | 10 | 96.87 ± 0.22 | 96.92 ± 0.20 |
| Circuits without entanglement | 78,106 | 10 | 97.15 ± 0.18 | 97.25 ± 0.19 |
| No circuits, features repeated | 78,042 | 10 | 97.13 ± 0.21 | 97.24 ± 0.22 |
| No circuits, plain 64 features | 76,122 | 10 | 97.11 ± 0.25 | 97.21 ± 0.23 |

## Paired differences (points, last epoch)

| Comparison | Seeds | Mean (95% CI) | Range over seeds | Seeds ahead | p |
|---|---|---|---|---|---|
| QuCNet circuits minus No circuits, features repeated | 10 | -0.22 (-0.37, -0.09) | -0.69 to +0.06 | 2/10 | 0.039 (Holm) |
| QuCNet circuits minus Classical block, same size | 10 | +0.04 (-0.11, +0.19) | -0.41 to +0.44 | 6/10 | 0.57 (Holm) |
| QuCNet circuits minus Circuits without entanglement | 10 | -0.24 (-0.42, -0.08) | -0.76 to +0.17 | 2/10 | 0.027 |
| QuCNet circuits minus No circuits, plain 64 features | 10 | -0.20 (-0.40, -0.02) | -0.83 to +0.22 | 2/10 | 0.11 |
| Classical block, same size minus No circuits, features repeated | 10 | -0.26 (-0.42, -0.09) | -0.61 to +0.24 | 3/10 | 0.037 |

## 200 epochs

| Model | Weights | Seeds | Test accuracy, last epoch (%) | Best epoch picked on the test images (%) |
|---|---|---|---|---|
| QuCNet circuits | 78,106 | 10 | 97.29 ± 0.22 | 97.42 ± 0.18 |
| No circuits, features repeated | 78,042 | 10 | 97.30 ± 0.24 | 97.44 ± 0.21 |

| Circuits minus none, 200 epochs | Seeds | Mean (95% t interval) | Range over seeds | Seeds ahead | Wilcoxon p |
|---|---|---|---|---|---|
| **Test: new seeds only** (2 to 9) | 8 | +0.00 (-0.30, +0.31) | -0.30 to +0.80 | 4/8 | 0.64 |
| All seeds (0 and 1 were known before the plan) | 10 | -0.01 (-0.24, +0.23) | -0.30 to +0.80 | 5/10 | 0.56 |
