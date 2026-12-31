# MLTQNN on EuroSAT: results

20 seeds. Test accuracy in %, mean and standard deviation. The same-size block chosen on validation images is `separable`.

## Primary tests

| | Test | Training images | Difference in points (95% CI) | Seeds ahead | Holm-corrected p |
|---|---|---|---|---|---|
| 1 | `quantum` minus `narrow` | 3,000 | +3.42 (+2.75, +4.15) | 20 of 20 | 0.00018 |
| 2 | `quantum` minus `narrow` | 300 | +12.43 (+10.78, +14.29) | 20 of 20 | 7.6e-06 |
| 3 | `quantum` minus `separable` | 3,000 | +1.69 (+1.28, +2.18) | 20 of 20 | 0.00018 |
| 4 | `quantum` minus `separable` | 300 | +6.76 (+5.59, +7.94) | 20 of 20 | 7.6e-06 |

## Every block, with its own tuned settings

| Block | Weights | 3,000 images | 300 images | In the paper |
|---|---|---|---|---|
| `quantum`: Their circuit | 198 | 95.09 ± 0.63 | 87.86 ± 1.77 | 95.4 ± 0.3 and 87.0 ± 1.1 |
| `no_entangling`: Circuit without trained entangling gates | 54 | 95.23 ± 0.67 | 89.03 ± 1.80 |  |
| `untrained`: Circuit with random, fixed angles | 0 | 94.79 ± 1.05 | 86.93 ± 1.86 |  |
| `narrow`: Their classical network (narrow) | 218 | 91.67 ± 1.49 | 75.43 ± 3.70 | 91.7 ± 2.4 and 74.9 ± 2.1 |
| `separable`: Same size, one kernel per channel | 205 | 93.40 ± 1.12 | 81.10 ± 2.11 |  |
| `factorised`: Same size, rows and columns | 192 | 94.78 ± 1.09 | 79.35 ± 6.76 |  |
| `wide`: Wider classical network, 925 weights | 925 | 94.24 ± 0.71 | 81.68 ± 2.32 |  |
| `nothing`: Nothing, plain average | 0 | 94.42 ± 0.75 | 85.19 ± 4.30 |  |
| `cosine`: Fixed cosine and sine | 0 | 95.01 ± 0.69 | 87.46 ± 2.06 |  |

## `quantum` minus each other block (secondary, uncorrected p)

| Block | Training images | Difference in points (95% CI) | Seeds ahead | p |
|---|---|---|---|---|
| `no_entangling` | 3,000 | -0.15 (-0.60, +0.29) | 10 of 20 | 0.68 |
| `no_entangling` | 300 | -1.17 (-2.10, -0.18) | 5 of 20 | 0.012 |
| `untrained` | 3,000 | +0.29 (-0.18, +0.80) | 11 of 20 | 0.34 |
| `untrained` | 300 | +0.93 (+0.17, +1.78) | 14 of 20 | 0.026 |
| `narrow` | 3,000 | +3.42 (+2.75, +4.15) | 20 of 20 | 8.8e-05 |
| `narrow` | 300 | +12.43 (+10.78, +14.29) | 20 of 20 | 1.9e-06 |
| `separable` | 3,000 | +1.69 (+1.28, +2.18) | 20 of 20 | 8.8e-05 |
| `separable` | 300 | +6.76 (+5.59, +7.94) | 20 of 20 | 1.9e-06 |
| `factorised` | 3,000 | +0.31 (-0.23, +0.88) | 11 of 20 | 0.35 |
| `factorised` | 300 | +8.51 (+6.07, +11.43) | 20 of 20 | 1.9e-06 |
| `wide` | 3,000 | +0.85 (+0.47, +1.29) | 17 of 20 | 0.00026 |
| `wide` | 300 | +6.18 (+5.13, +7.28) | 20 of 20 | 8.8e-05 |
| `nothing` | 3,000 | +0.67 (+0.19, +1.16) | 15 of 20 | 0.021 |
| `nothing` | 300 | +2.67 (+0.73, +4.83) | 13 of 20 | 0.076 |
| `cosine` | 3,000 | +0.08 (-0.36, +0.52) | 10 of 20 | 0.87 |
| `cosine` | 300 | +0.40 (-0.72, +1.48) | 12 of 20 | 0.38 |

## With the paper's own settings (learning rate 0.01, alpha 5)

| Training images | `quantum` | `narrow` | Difference in points (95% CI) | Seeds ahead | p |
|---|---|---|---|---|---|
| 3,000 | 94.90 ± 0.87 | 90.68 ± 1.80 | +4.22 (+3.36, +5.16) | 20 of 20 | 1.9e-06 |
| 300 | 87.51 ± 1.70 | 69.08 ± 5.72 | +18.43 (+15.66, +21.19) | 20 of 20 | 1.9e-06 |

## Runs that end far below the others

Runs more than 5 points below the median of their block.

| Block | 3,000 images | 300 images |
|---|---|---|
| `quantum` | 0 (lowest 93.9) | 0 (lowest 84.0) |
| `no_entangling` | 0 (lowest 94.1) | 0 (lowest 85.1) |
| `untrained` | 0 (lowest 92.4) | 0 (lowest 82.7) |
| `narrow` | 0 (lowest 88.0) | 3 (lowest 66.3) |
| `separable` | 0 (lowest 90.5) | 0 (lowest 76.8) |
| `factorised` | 0 (lowest 92.3) | 3 (lowest 57.1) |
| `wide` | 0 (lowest 91.7) | 1 (lowest 75.4) |
| `nothing` | 0 (lowest 92.1) | 4 (lowest 74.0) |
| `cosine` | 0 (lowest 93.4) | 0 (lowest 84.0) |
| `quantum`, the paper's settings | 0 (lowest 92.7) | 0 (lowest 85.3) |
| `narrow`, the paper's settings | 0 (lowest 86.6) | 6 (lowest 58.1) |

## Settings chosen on validation images

| Block | 3,000 images | 300 images |
|---|---|---|
| `quantum` | learning rate 0.01, alpha 1 | learning rate 0.003, alpha 5 |
| `no_entangling` | learning rate 0.01, alpha 10 | learning rate 0.003, alpha 1 |
| `untrained` | learning rate 0.003, alpha 5 | learning rate 0.003, alpha 1 |
| `narrow` | learning rate 0.003, alpha 10 | learning rate 0.003, alpha 10 |
| `separable` | learning rate 0.003, alpha 1 | learning rate 0.003, alpha 5 |
| `factorised` | learning rate 0.003, alpha 10 | learning rate 0.003, alpha 5 |
| `wide` | learning rate 0.003, alpha 1 | learning rate 0.003, alpha 5 |
| `nothing` | learning rate 0.01, alpha 10 | learning rate 0.01, alpha 1 |
| `cosine` | learning rate 0.003, alpha 1 | learning rate 0.003, alpha 10 |

## A learning rate below the grid (added after the results)

Mean validation accuracy over seeds 900-902, same alpha. No test image was used.

| Block | Training images | Chosen rate | Accuracy | With 0.001 | Change |
|---|---|---|---|---|---|
| `quantum` | 3,000 | 0.01 | 95.20 | 94.27 | -0.93 |
| `quantum` | 300 | 0.003 | 87.83 | 87.00 | -0.83 |
| `cosine` | 3,000 | 0.003 | 95.23 | 94.33 | -0.90 |
| `cosine` | 300 | 0.003 | 87.47 | 86.40 | -1.07 |
| `narrow` | 3,000 | 0.003 | 91.60 | 87.70 | -3.90 |
| `narrow` | 300 | 0.003 | 77.57 | 77.30 | -0.27 |
| `separable` | 3,000 | 0.003 | 93.83 | 93.40 | -0.43 |
| `separable` | 300 | 0.003 | 83.10 | 83.43 | +0.33 |
| `factorised` | 3,000 | 0.003 | 94.57 | 94.13 | -0.43 |
| `factorised` | 300 | 0.003 | 78.60 | 79.33 | +0.73 |
| `wide` | 3,000 | 0.003 | 94.00 | 94.40 | +0.40 |
| `wide` | 300 | 0.003 | 81.40 | 81.13 | -0.27 |
