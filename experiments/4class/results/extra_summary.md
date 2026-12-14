# Extra tests: where could a quantum model differ? (held-out test, mean ± std over seeds)

## 1. Geometric difference (Huang et al. 2021)

g(K_C || K_Q) for the chosen QSVM kernel vs the chosen RBF kernel and a linear kernel, on N stratified training images (kernels scaled to trace N). A quantum prediction advantage is only possible when g is of order sqrt(N).

| subset | N | sqrt(N) | g(RBF‖Q), λ=0.001 / 0.01 / 0.1 | g(linear‖Q), λ=0.001 / 0.01 / 0.1 |
|---|---|---|---|---|
| easy | 249 | 15.8 | 2.1 / 2.0 / 1.9 | 56.4 / 17.9 / 5.8 |
| easy | 499 | 22.3 | 2.2 / 2.1 / 1.9 | 82.9 / 26.3 / 8.4 |
| easy | 1000 | 31.6 | 2.3 / 2.1 / 2.0 | 114.4 / 36.2 / 11.5 |
| easy | 2001 | 44.7 | 2.3 / 2.2 / 2.1 | 163.3 / 51.7 / 16.4 |
| median | 250 | 15.8 | 2.6 / 2.5 / 2.3 | 73.9 / 23.4 / 7.5 |
| median | 500 | 22.4 | 2.8 / 2.7 / 2.5 | 101.3 / 32.1 / 10.2 |
| median | 1000 | 31.6 | 3.0 / 2.8 / 2.6 | 143.5 / 45.4 / 14.4 |
| median | 1999 | 44.7 | 3.2 / 3.0 / 2.7 | 204.5 / 64.7 / 20.5 |
| hard | 250 | 15.8 | 19.1 / 9.6 / 4.7 | 93.0 / 29.4 / 9.3 |
| hard | 500 | 22.4 | 24.3 / 12.3 / 5.9 | 124.9 / 39.5 / 12.5 |
| hard | 1000 | 31.6 | 31.8 / 15.6 / 7.2 | 177.3 / 56.1 / 17.7 |
| hard | 1999 | 44.7 | 42.1 / 20.2 / 9.2 | 252.1 / 79.7 / 25.2 |

## 2. Parameter efficiency (hard; same 256→w projection + BN + tanh and w→4 readout; only the middle block differs)

| width w | middle block | middle-block weights | total trainable | test accuracy |
|---|---|---|---|---|
| 2 | none (bottleneck only) | 0 | 530 | 94.54 ± 0.00 (n=3) |
| 2 | classical Linear(w,w)+tanh | 6 | 536 | 94.20 ± 0.23 (n=3) |
| 2 | 2-qubit VQC, 1 layer(s) | 2 | 532 | 73.80 ± 2.26 (n=3) |
| 2 | 2-qubit VQC, 2 layer(s) | 4 | 534 | 94.46 ± 0.31 (n=3) |
| 2 | 2-qubit VQC, 4 layer(s) | 8 | 538 | 94.50 ± 0.60 (n=3) |
| 4 | none (bottleneck only) | 0 | 1056 | 95.70 ± 0.17 (n=3) |
| 4 | classical Linear(w,w)+tanh | 20 | 1076 | 95.58 ± 0.06 (n=3) |
| 4 | 4-qubit VQC, 1 layer(s) | 4 | 1060 | 89.08 ± 8.26 (n=3) |
| 4 | 4-qubit VQC, 2 layer(s) | 8 | 1064 | 94.69 ± 0.11 (n=3) |
| 4 | 4-qubit VQC, 4 layer(s) | 16 | 1072 | 95.13 ± 0.20 (n=3) |
| 8 | none (bottleneck only) | 0 | 2108 | 95.70 ± 0.13 (n=3) |
| 8 | classical Linear(w,w)+tanh | 72 | 2180 | 95.51 ± 0.20 (n=3) |
| 8 | 8-qubit VQC, 1 layer(s) | 8 | 2116 | 95.30 ± 0.14 (n=3) |
| 8 | 8-qubit VQC, 2 layer(s) | 16 | 2124 | 95.64 ± 0.12 (n=3) |
| 8 | 8-qubit VQC, 4 layer(s) | 32 | 2140 | 95.64 ± 0.21 (n=3) |

## 3. Flipped training labels (hard; val/test labels clean)

| flipped | VQC | classical 8-unit head | QSVM | RBF SVM |
|---|---|---|---|---|
| 0% | 95.62 ± 0.24 (n=3) | 95.51 ± 0.20 (n=3) | 95.17 ± 0.00 (n=3) | 95.81 ± 0.00 (n=3) |
| 20% | 95.62 ± 0.23 (n=3) | 95.37 ± 0.18 (n=3) | 94.94 ± 0.23 (n=3) | 95.01 ± 0.16 (n=3) |
| 40% | 94.81 ± 0.47 (n=3) | 95.07 ± 0.22 (n=3) | 94.33 ± 0.17 (n=3) | 94.20 ± 0.16 (n=3) |

Heads only, all seeds pooled (seeds 0-2 from the table above plus seeds 3-9):

| flipped | VQC | classical 8-unit head | no middle block | VQC − classical, per seed (mean, wins/seeds) |
|---|---|---|---|---|
| 20% | 95.51 ± 0.42 (n=10) | 95.50 ± 0.25 (n=10) | 95.53 ± 0.21 (n=7) | +0.01 pp, 5/10 |
| 40% | 95.08 ± 0.38 (n=10) | 95.05 ± 0.29 (n=10) | 95.05 ± 0.35 (n=7) | +0.03 pp, 6/10 |

## 4. All 10 classes

| model | test accuracy |
|---|---|
| classical 8-unit head | 95.61 ± 0.06 (n=3) |
| 8-qubit VQC head (basic, 4 layers, linear readout) | 94.63 ± 0.31 (n=3) |
| linear layer on all 256 features | 95.67 ± 0.19 (n=3) |
| 8-qubit QSVM (PCA-8) | 95.28 |
| RBF SVM (PCA-8) | 95.09 |

QSVM vs RBF SVM, exact McNemar on the same 4,050 test images: QSVM-only correct 11, RBF-only correct 3, p = 0.057. Validation preferred the RBF SVM (95.31 vs 95.21).

## 5. Re-creation of the Sebastianelli et al. 2022 design (30 epochs, with BatchNorm after the 4-unit layer; trained from scratch, 10 classes)

| middle block | trainable params | test accuracy |
|---|---|---|
| 4-qubit RealAmplitudes-style circuit | 26686 | 79.85 ± 2.44 (n=3) |
| classical 16-node layer (paper's "Classical v1") | 26758 | 88.37 ± 1.28 (n=3) |
| 4-qubit circuit, no entanglement, no trainable gates | 26678 | 84.79 ± 1.92 (n=3) |
| nothing (4 tanh units straight to output) | 26558 | 88.71 ± 0.54 (n=3) |

## 5. Re-creation of the Sebastianelli et al. 2022 design (15 epochs, no BatchNorm: unstable, shown for completeness; trained from scratch, 10 classes)

| middle block | trainable params | test accuracy |
|---|---|---|
| 4-qubit RealAmplitudes-style circuit | 26678 | 54.84 ± 7.98 (n=2) |
| classical 16-node layer (paper's "Classical v1") | 26750 | 62.11 ± 17.12 (n=2) |
| 4-qubit circuit, no entanglement, no trainable gates | 26670 | 28.09 ± 0.09 (n=2) |
| nothing (4 tanh units straight to output) | 26550 | 60.44 ± 9.16 (n=2) |

