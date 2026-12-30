# Sebastianelli et al.: circuit against dense layer, 10 seeds

| Images | Seeds | Circuit | Dense layer | Difference (95% CI) | Seeds ahead | p | Holm p | Verdict |
|---|---|---|---|---|---|---|---|---|
| RGB | 0-9 | 84.92 ± 1.20 | 85.32 ± 0.78 | -0.40 (-1.26, +0.42) | 3 of 10 | 0.576 | 0.576 | not supported; a gain of 9 points is excluded |
| RGB | 3-9 (new) | 84.55 ± 0.94 | 85.37 ± 0.92 | -0.82 (-1.77, +0.11) | 1 of 7 | 0.172 | | descriptive |
| 13 bands | 0-9 | 94.71 ± 0.39 | 94.95 ± 0.34 | -0.23 (-0.59, +0.13) | 4 of 10 | 0.287 | 0.574 | not supported; a gain of 9 points is excluded |
| 13 bands | 3-9 (new) | 94.63 ± 0.42 | 94.89 ± 0.37 | -0.26 (-0.74, +0.25) | 3 of 7 | 0.406 | | descriptive |

Test accuracy in %, mean ± standard deviation over seeds.

## What three seeds could have shown

- RGB: over the 120 ways to pick three of the ten seeds, the mean difference runs from -1.86 to +1.31, and the circuit is ahead in 27%.
- 13 bands: over the 120 ways to pick three of the ten seeds, the mean difference runs from -0.89 to +0.48, and the circuit is ahead in 23%.
