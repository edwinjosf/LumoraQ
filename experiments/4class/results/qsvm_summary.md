# QSVM vs classical RBF SVM (held-out test)

Same clean split, subsets and frozen backbone as the VQC runs. Features: backbone (256-d) -> PCA to 8 dims fit on train -> standardised. Hyper-parameters chosen on validation.

## Full training set

| model | easy | median | hard |
|---|---|---|---|
| 8-qubit QSVM (PCA-8 features) | 99.71 [99.32, 99.91] | 98.29 [97.52, 98.87] | 95.17 [94.00, 96.18] |
| classical RBF SVM (PCA-8 features) | 99.65 [99.24, 99.87] | 98.48 [97.74, 99.02] | 95.81 [94.70, 96.74] |
| RBF SVM on all 256 features (reference) | 99.59 | 98.54 | 95.56 |
| 8-qubit VQC head (earlier run, 5 seeds) | 99.63 ± 0.03 | 92.55 ± 12.18 | 95.39 ± 0.29 |
| classical 8-unit head (earlier run, 5 seeds) | 99.65 ± 0.05 | 98.72 ± 0.12 | 95.83 ± 0.16 |

SVM results are deterministic for a given training set; brackets are 95 % Clopper-Pearson intervals over test images. The earlier VQC/classical heads learn their own 256->8 projection and train on augmented views, so they are context, not a matched comparison.

Paired test (exact McNemar, same test images):

- easy: QSVM right & RBF wrong 1, RBF right & QSVM wrong 0, p = 1
- median: QSVM right & RBF wrong 4, RBF right & QSVM wrong 7, p = 0.549
- hard: QSVM right & RBF wrong 9, RBF right & QSVM wrong 19, p = 0.0872

Chosen settings and kernel concentration (off-diagonal train-kernel values, mean ± std):

- easy: QSVM map=ry bandwidth=0.3 C=100 (val 99.83), off-diag 0.514 ± 0.190; RBF gamma=0.125 C=10 (val 99.83), off-diag 0.214 ± 0.203
- median: QSVM map=zz bandwidth=0.2 C=100 (val 98.67), off-diag 0.580 ± 0.155; RBF gamma=0.125 C=10 (val 98.73), off-diag 0.214 ± 0.193
- hard: QSVM map=ry bandwidth=0.75 C=10 (val 96.32), off-diag 0.088 ± 0.150; RBF gamma=0.0375 C=100 (val 96.00), off-diag 0.583 ± 0.182

Concentration across the bandwidth grid (QSVM, from the validation sweep):

| subset | map | b=0.05 | b=0.1 | b=0.2 | b=0.3 | b=0.5 | b=0.75 | b=1.0 |
|---|---|---|---|---|---|---|---|---|
| easy | ry | val 99.77, std 0.011 | val 99.83, std 0.041 | val 99.71, std 0.126 | val 99.83, std 0.190 | val 99.77, std 0.208 | val 99.71, std 0.160 | val 99.71, std 0.120 |
| easy | zz | val 99.77, std 0.021 | val 99.77, std 0.070 | val 99.83, std 0.158 | val 99.77, std 0.191 | val 99.65, std 0.141 | val 99.36, std 0.074 | val 97.74, std 0.043 |
| median | ry | val 98.41, std 0.011 | val 98.35, std 0.041 | val 98.48, std 0.126 | val 98.48, std 0.191 | val 98.48, std 0.201 | val 98.60, std 0.144 | val 98.22, std 0.101 |
| median | zz | val 98.22, std 0.021 | val 98.41, std 0.069 | val 98.67, std 0.155 | val 98.54, std 0.177 | val 98.29, std 0.118 | val 96.19, std 0.052 | val 89.02, std 0.025 |
| hard | ry | val 95.56, std 0.012 | val 95.81, std 0.046 | val 96.06, std 0.141 | val 96.06, std 0.208 | val 96.19, std 0.213 | val 96.32, std 0.150 | val 95.56, std 0.102 |
| hard | zz | val 95.68, std 0.023 | val 95.87, std 0.078 | val 96.13, std 0.171 | val 95.94, std 0.188 | val 94.79, std 0.121 | val 92.25, std 0.049 | val 81.59, std 0.023 |

## Low-data (fraction of the training set, 5 random stratified draws each)

| subset | train fraction | n train | QSVM | RBF SVM | QSVM - RBF (per draw) |
|---|---|---|---|---|---|
| easy | 1% | 80 | 99.43 ± 0.22 | 99.48 ± 0.24 | -0.05 (min -0.12, max +0.06) |
| easy | 5% | 402 | 99.64 ± 0.04 | 99.61 ± 0.02 | +0.03 (min +0.00, max +0.06) |
| easy | 10% | 805 | 99.65 ± 0.06 | 99.65 ± 0.06 | +0.00 (min +0.00, max +0.00) |
| easy | 25% | 2012 | 99.64 ± 0.02 | 99.63 ± 0.05 | +0.01 (min -0.06, max +0.12) |
| median | 1% | 74 | 96.71 ± 0.40 | 96.60 ± 0.39 | +0.11 (min -0.13, max +0.32) |
| median | 5% | 368 | 97.80 ± 0.46 | 98.02 ± 0.14 | -0.22 (min -0.89, max +0.06) |
| median | 10% | 735 | 98.02 ± 0.19 | 97.82 ± 0.26 | +0.20 (min +0.06, max +0.38) |
| median | 25% | 1838 | 97.94 ± 0.26 | 98.10 ± 0.27 | -0.15 (min -0.25, max +0.00) |
| hard | 1% | 74 | 92.28 ± 0.74 | 92.37 ± 1.27 | -0.09 (min -1.21, max +0.83) |
| hard | 5% | 368 | 94.17 ± 0.40 | 94.03 ± 0.35 | +0.14 (min -0.06, max +0.38) |
| hard | 10% | 735 | 94.27 ± 0.19 | 94.34 ± 0.20 | -0.06 (min -0.19, max +0.13) |
| hard | 25% | 1838 | 94.93 ± 0.34 | 94.86 ± 0.31 | +0.08 (min -0.32, max +0.38) |
