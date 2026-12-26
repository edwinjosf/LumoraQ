# Raw pixels, no CNN: 8-qubit VQC vs classical models (hard subset, held-out test)

Input: greyscale, 4x4 average-pooled (16 numbers), standardised. Classical models are tuned over lr {1e-2, 3e-2, 1e-1, 3e-1} x epochs {25, 100, 300} on validation; the VQC over the smaller grid shown.

| model | weights | seeds | test accuracy (mean ± std) | per seed |
|---|---|---|---|---|
| 8-qubit VQC, 3 re-uploading layers, 100 epochs, lr {3e-2, 1e-1} | 124 | 5 | 50.98 ± 0.95 | 49.8, 52.1, 52.1, 50.7, 50.2 |
| 8-qubit VQC, same, 25 epochs, lr {1e-2, 3e-2} | 124 | 3 | 49.52 ± 0.40 | 49.2, 49.3, 50.1 |
| MLP 16-6-4, tanh | 130 | 5 | 47.39 ± 0.76 | 47.4, 46.9, 46.6, 47.2, 48.8 |
| MLP 16-6-4, ReLU | 130 | 5 | 47.45 ± 0.90 | 46.5, 48.6, 48.5, 46.9, 46.8 |
| cos/sin(s x) features (frequency 1) -> 3 tanh -> 4 | 131 | 5 | 49.54 ± 0.51 | 49.5, 50.5, 49.0, 49.5, 49.3 |
| cos/sin(k s x), k = 1..3 -> 1 tanh -> 4 | 121 | 5 | 48.01 ± 0.47 | 48.4, 47.9, 48.6, 47.2, 47.9 |
| cos/sin(k s x), k = 1..3 -> 3 tanh -> 4 | 323 | 5 | 49.19 ± 1.50 | 49.0, 46.8, 51.1, 50.4, 48.7 |
| cos/sin(k s x), k = 1..3 -> linear 4 | 404 | 5 | 44.37 ± 0.42 | 44.6, 43.6, 44.5, 44.4, 44.8 |

VQC (100 epochs) minus best weight-matched classical model (frequency-1 cos/sin), same seeds [0, 1, 2, 3, 4]: +0.32, +1.65, +3.11, +1.27, +0.89 pp; mean +1.45 pp, VQC ahead on 5/5 seeds, paired t-test p = 0.037.

Chance is 25 %. A CNN on full images gets about 95 % on this subset, so this is a deliberately starved, low-capacity regime.
