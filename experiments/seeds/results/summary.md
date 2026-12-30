# How often would three seeds have shown a gain?

20 planned comparisons with at least 10 seeds. Circuit minus classical, points of test accuracy. "Lead" and "0.5 or more" are shares of all
ways to pick three of the seeds.

| Study | Circuit against | Seeds | All seeds (95% CI) | SD | Range over three-seed picks | Lead | 0.5 or more | Ahead in all three | Reported gain | Reached it |
|---|---|---|---|---|---|---|---|---|---|---|
| Sebastianelli, RGB | dense layer | 10 | -0.40 (-1.26, +0.42) | 1.42 | -1.86 to +1.31 | 27% | 13% | <1% | 9.00 | 0% |
| Sebastianelli, 13 bands | dense layer | 10 | -0.23 (-0.59, +0.13) | 0.62 | -0.89 to +0.48 | 23% | 0% | 3% | 9.00 | 0% |
| QMC-Net | same-size block | 10 | -0.60 (-0.92, -0.27) | 0.55 | -1.24 to +0.06 | <1% | 0% | 0% | - | - |
| QMC-Net | no circuit | 10 | +6.44 (+6.06, +6.83) **real gain** | 0.66 | +5.70 to +7.18 | 100% | 100% | 100% | 9.26 | 0% |
| QuCNet, 50 epochs | same-size block | 10 | +0.04 (-0.11, +0.19) | 0.25 | -0.26 to +0.31 | 64% | 0% | 17% | - | - |
| QuCNet, 50 epochs | no circuit | 10 | -0.22 (-0.37, -0.09) | 0.24 | -0.49 to +0.03 | 2% | 0% | 0% | 0.78 | 0% |
| QuCNet, 200 epochs | no circuit | 10 | -0.01 (-0.18, +0.20) | 0.33 | -0.28 to +0.35 | 38% | 0% | 8% | 0.78 | 0% |
| Bui and Vo, authors' recipe | same-size head | 10 | +1.30 (-11.37, +16.74) | 24.55 | -18.14 to +30.82 | 48% | 46% | 3% | 2.40 | 39% |
| Bui and Vo, authors' recipe | two-layer head | 10 | -15.60 (-20.33, -10.78) | 8.18 | -25.00 to -5.77 | 0% | 0% | 0% | 4.30 | 0% |
| Bui and Vo, better recipe | same-size head | 10 | -0.33 (-0.70, +0.05) | 0.64 | -1.05 to +0.39 | 15% | 0% | <1% | 2.40 | 0% |
| Bui and Vo, better recipe | two-layer head | 10 | -1.17 (-1.70, -0.73) | 0.83 | -2.09 to -0.41 | 0% | 0% | 0% | 4.30 | 0% |
| Bui and Vo, first study, 64 px | same-size head | 20 | -2.22 (-2.63, -1.80) | 0.98 | -3.52 to -0.97 | 0% | 0% | 0% | 2.40 | 0% |
| Bui and Vo, first study, 64 px | linear head | 20 | -5.44 (-5.91, -4.94) | 1.15 | -7.05 to -3.52 | 0% | 0% | 0% | - | - |
| Bui and Vo, first study, 224 px | same-size head | 20 | -2.12 (-2.43, -1.81) | 0.72 | -3.21 to -1.05 | 0% | 0% | 0% | 2.40 | 0% |
| Bui and Vo, first study, 224 px | linear head | 20 | -4.03 (-4.45, -3.63) | 0.96 | -5.61 to -2.65 | 0% | 0% | 0% | - | - |
| Raw pixels, 4 classes | best same-size model | 20 | -0.02 (-0.51, +0.43) | 1.12 | -2.05 to +1.27 | 51% | 21% | 14% | - | - |
| 16 qubits, EuroSAT | same-size block | 10 | +0.03 (-0.04, +0.12) | 0.14 | -0.12 to +0.19 | 67% | 0% | 29% | - | - |
| 16 qubits, EuroSAT | no circuit | 10 | +0.03 (-0.12, +0.19) | 0.27 | -0.26 to +0.35 | 55% | 0% | 3% | - | - |
| 16 qubits, RESISC45 | same-size block | 10 | -0.03 (-0.37, +0.35) | 0.62 | -0.57 to +0.71 | 46% | 6% | <1% | - | - |
| 16 qubits, RESISC45 | no circuit | 10 | +0.11 (-0.22, +0.46) | 0.59 | -0.47 to +0.85 | 64% | 8% | 3% | - | - |

## The 19 comparisons without a real gain, by number of seeds

| Seeds | Average share with a lead | Average share with 0.5 or more | Comparisons where a lead of 0.5 is possible |
|---|---|---|---|
| 1 | 28% | 11% | 8 of 19 |
| 3 | 26% | 5% | 5 of 19 |
| 5 | 27% | 4% | 4 of 19 |
| 3, not paired | 27% | 5% | 9 of 19 |

"Not paired": any three circuit runs against any three classical runs, as when a paper does not match its seeds.

## Reaching the reported gain

| Study | Circuit against | Reported gain | One seed | Three seeds | Three seeds, not paired |
|---|---|---|---|---|---|
| Sebastianelli, RGB | dense layer | 9.00 | 0% | 0% | 0% |
| Sebastianelli, 13 bands | dense layer | 9.00 | 0% | 0% | 0% |
| QMC-Net | no circuit | 9.26 | 0% | 0% | 0% |
| QuCNet, 50 epochs | no circuit | 0.78 | 0% | 0% | 0% |
| QuCNet, 200 epochs | no circuit | 0.78 | 10% | 0% | 0% |
| Bui and Vo, authors' recipe | same-size head | 2.40 | 40% | 39% | 42% |
| Bui and Vo, authors' recipe | two-layer head | 4.30 | 0% | 0% | 0% |
| Bui and Vo, better recipe | same-size head | 2.40 | 0% | 0% | 0% |
| Bui and Vo, better recipe | two-layer head | 4.30 | 0% | 0% | 0% |
| Bui and Vo, first study, 64 px | same-size head | 2.40 | 0% | 0% | 0% |
| Bui and Vo, first study, 224 px | same-size head | 2.40 | 0% | 0% | 0% |
