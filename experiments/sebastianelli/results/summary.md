# Sebastianelli et al. re-creation from the authors' code (50 epochs, Adam 2e-4, 70/15/15 split)

## 13 bands (EuroSAT MS)

| model | params | test acc. % (mean ± sd) | n | seeds | paper % | diff. vs Real Amp. (paired p) |
|---|---|---|---|---|---|---|
| 4-qubit Real Amplitudes circuit (8 angles) | 43634 | 94.71 ± 0.39 | 10 | 0,1,2,3,4,5,6,7,8,9 | 92 |  |
| same model, circuit -> Linear(8,16) | 43778 | 94.95 ± 0.34 | 10 | 0,1,2,3,4,5,6,7,8,9 | -- | +0.23 pts (p=0.259, n=10) |
| 4-qubit Bell circuit | 34414 | 93.12 ± 1.80 | 3 | 0,1,2 | 84 | -1.79 pts (p=0.183, n=3) |
| 4-qubit circuit, no entanglement | 34414 | 94.48 ± 1.59 | 3 | 0,1,2 | 79 | -0.44 pts (p=0.633, n=3) |
| Classical v1 (8-16 dense) | 43778 | 95.27 ± 0.44 | 3 | 0,1,2 | 82-83 | +0.35 pts (p=0.380, n=3) |
| Classical v2 (128-64-32 dense) | 330730 | 94.81 ± 0.32 | 3 | 0,1,2 | 83 | -0.10 pts (p=0.659, n=3) |

Per-class F1 (mean over seeds):

| model | Annual | Forest | Herbac | Highwa | Indust | Pastur | Perman | Reside | River | SeaLak |
|---|---|---|---|---|---|---|---|---|---|---|
| q_realamp | 0.95 | 0.98 | 0.94 | 0.91 | 0.95 | 0.93 | 0.92 | 0.95 | 0.95 | 0.98 |
| c_match | 0.95 | 0.99 | 0.94 | 0.90 | 0.94 | 0.92 | 0.92 | 0.96 | 0.95 | 0.99 |
| q_bell | 0.92 | 0.98 | 0.94 | 0.84 | 0.93 | 0.90 | 0.92 | 0.95 | 0.92 | 0.98 |
| q_noent | 0.93 | 0.98 | 0.93 | 0.90 | 0.93 | 0.93 | 0.93 | 0.95 | 0.95 | 0.99 |
| c_v1 | 0.95 | 0.99 | 0.94 | 0.91 | 0.94 | 0.93 | 0.92 | 0.96 | 0.96 | 0.99 |
| c_v2 | 0.95 | 0.99 | 0.94 | 0.89 | 0.94 | 0.92 | 0.92 | 0.96 | 0.95 | 0.99 |

## RGB (EuroSAT jpg, as in the authors' code)

| model | params | test acc. % (mean ± sd) | n | seeds | paper % | diff. vs Real Amp. (paired p) |
|---|---|---|---|---|---|---|
| 4-qubit Real Amplitudes circuit (8 angles) | 42194 | 84.92 ± 1.20 | 10 | 0,1,2,3,4,5,6,7,8,9 | 92 |  |
| same model, circuit -> Linear(8,16) | 42338 | 85.32 ± 0.78 | 10 | 0,1,2,3,4,5,6,7,8,9 | -- | +0.40 pts (p=0.399, n=10) |
| 4-qubit Bell circuit | 32974 | 83.19 ± 0.14 | 3 | 0,1,2 | 84 | -2.58 pts (p=0.098, n=3) |
| 4-qubit circuit, no entanglement | 32974 | 83.89 ± 1.12 | 3 | 0,1,2 | 79 | -1.88 pts (p=0.200, n=3) |
| Classical v1 (8-16 dense) | 42338 | 67.43 ± 11.67 | 3 | 0,1,2 | 82-83 | -18.34 pts (p=0.125, n=3) |
| Classical v2 (128-64-32 dense) | 329290 | 84.55 ± 1.54 | 3 | 0,1,2 | 83 | -1.22 pts (p=0.517, n=3) |

Per-class F1 (mean over seeds):

| model | Annual | Forest | Herbac | Highwa | Indust | Pastur | Perman | Reside | River | SeaLak |
|---|---|---|---|---|---|---|---|---|---|---|
| q_realamp | 0.85 | 0.96 | 0.78 | 0.71 | 0.92 | 0.84 | 0.74 | 0.94 | 0.74 | 0.96 |
| c_match | 0.86 | 0.96 | 0.78 | 0.69 | 0.92 | 0.83 | 0.75 | 0.94 | 0.76 | 0.96 |
| q_bell | 0.83 | 0.95 | 0.75 | 0.66 | 0.92 | 0.81 | 0.72 | 0.92 | 0.72 | 0.97 |
| q_noent | 0.83 | 0.95 | 0.79 | 0.63 | 0.90 | 0.82 | 0.77 | 0.91 | 0.73 | 0.96 |
| c_v1 | 0.71 | 0.84 | 0.46 | 0.28 | 0.90 | 0.50 | 0.57 | 0.88 | 0.37 | 0.90 |
| c_v2 | 0.86 | 0.96 | 0.77 | 0.66 | 0.92 | 0.81 | 0.76 | 0.94 | 0.75 | 0.96 |
