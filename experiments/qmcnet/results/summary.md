## Test accuracy (%)

| Encoder block | Weights | Seeds | Last epoch | Best validation epoch | Paper |
|---|---|---|---|---|---|
| QMC-Net circuits | 9,396 | 10 | 92.22 ± 0.48 | 92.28 ± 0.55 | 93.8 |
| Classical block, same size | 9,383 | 10 | 92.81 ± 0.53 | 92.80 ± 0.45 |  |
| Circuits without entanglement | 9,267 | 10 | 92.99 ± 0.37 | 92.96 ± 0.33 |  |
| Cosine, no weights | 8,853 | 10 | 92.42 ± 0.38 | 92.57 ± 0.35 |  |
| Nothing (paper's ablation) | 8,853 | 10 | 85.78 ± 0.47 | 86.15 ± 0.51 | 84.54 |
| Small CNN (separate model) | 8,258 | 7 | 93.41 ± 0.36 | 93.86 ± 0.24 |  |

## Paired differences (points)

| Comparison | Seeds | Last epoch (95% CI) | Seeds ahead | p | Best validation epoch |
|---|---|---|---|---|---|
| QMC-Net circuits minus Nothing (paper's ablation) | 10 | +6.44 (+6.06, +6.83) | 10/10 | 0.0039 (Holm) | +6.14 |
| QMC-Net circuits minus Classical block, same size | 10 | -0.60 (-0.92, -0.27) | 2/10 | 0.014 (Holm) | -0.52 |
| QMC-Net circuits minus Circuits without entanglement | 10 | -0.77 (-1.11, -0.47) | 0/10 | 0.002 | -0.67 |
| QMC-Net circuits minus Cosine, no weights | 10 | -0.20 (-0.66, +0.16) | 3/10 | 0.44 | -0.29 |
| QMC-Net circuits minus Small CNN (separate model) | 7 | -1.05 (-1.39, -0.73) | 0/7 | 0.016 | -1.47 |
| Classical block, same size minus Nothing (paper's ablation) | 10 | +7.03 (+6.73, +7.34) | 10/10 | 0.002 | +6.65 |
