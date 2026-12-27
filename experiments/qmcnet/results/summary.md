## Test accuracy (%)

| Encoder block | Weights | Seeds | Last epoch | Best validation epoch | Paper |
|---|---|---|---|---|---|
| QMC-Net circuits | 9,396 | 10 | 92.22 ± 0.48 | 92.28 ± 0.55 | 93.8 |
| Classical block, same size | 9,383 | 10 | 92.81 ± 0.53 | 92.80 ± 0.45 |  |
| Circuits without entanglement | 9,267 | 10 | 92.99 ± 0.37 | 92.96 ± 0.33 |  |
| Cosine, no weights | 8,853 | 10 | 92.42 ± 0.38 | 92.57 ± 0.35 |  |
| Nothing (paper's ablation) | 8,853 | 10 | 85.78 ± 0.47 | 86.15 ± 0.51 | 84.54 |
| One generic circuit for all bands | 9,001 | 5 | 92.44 ± 0.45 | 92.43 ± 0.35 | 92.04 |
| Small CNN (separate model) | 8,258 | 10 | 93.52 ± 0.39 | 93.89 ± 0.25 |  |
| QMC-Net circuits + residual | 21,828 | 5 | 90.29 ± 0.72 | 91.29 ± 0.36 | 94.69 |
| Classical block + residual | 21,815 | 5 | 91.83 ± 0.26 | 92.49 ± 0.44 |  |
| QMC-Net circuits, small initial angles (exploratory) | 9,396 | 5 | 92.42 ± 0.61 | 92.71 ± 0.39 |  |

## Paired differences (points)

| Comparison | Seeds | Last epoch (95% CI) | Seeds ahead | p | Best validation epoch |
|---|---|---|---|---|---|
| QMC-Net circuits minus Nothing (paper's ablation) | 10 | +6.44 (+6.06, +6.83) | 10/10 | 0.0039 (Holm) | +6.14 |
| QMC-Net circuits minus Classical block, same size | 10 | -0.60 (-0.92, -0.27) | 2/10 | 0.014 (Holm) | -0.52 |
| QMC-Net circuits minus Circuits without entanglement | 10 | -0.77 (-1.11, -0.47) | 0/10 | 0.002 | -0.67 |
| QMC-Net circuits minus Cosine, no weights | 10 | -0.20 (-0.66, +0.16) | 3/10 | 0.44 | -0.29 |
| QMC-Net circuits minus Small CNN (separate model) | 10 | -1.31 (-1.74, -0.93) | 0/10 | 0.002 | -1.60 |
| QMC-Net circuits minus One generic circuit for all bands | 5 | -0.03 (-0.55, +0.54) | 2/5 | 1 | +0.06 |
| Classical block, same size minus Nothing (paper's ablation) | 10 | +7.03 (+6.73, +7.34) | 10/10 | 0.002 | +6.65 |
| QMC-Net circuits + residual minus Classical block + residual | 5 | -1.54 (-2.21, -0.81) | 0/5 | 0.062 | -1.20 |
| QMC-Net circuits + residual minus QMC-Net circuits | 5 | -2.12 (-2.90, -1.61) | 0/5 | 0.062 | -1.20 |
| QMC-Net circuits, small initial angles (exploratory) minus QMC-Net circuits | 5 | +0.01 (-0.33, +0.35) | 2/5 | 0.88 | +0.22 |
| QMC-Net circuits, small initial angles (exploratory) minus Classical block, same size | 5 | -0.78 (-1.24, -0.08) | 1/5 | 0.12 | -0.36 |
| QMC-Net circuits, small initial angles (exploratory) minus Circuits without entanglement | 5 | -0.63 (-0.87, -0.36) | 0/5 | 0.062 | -0.39 |
