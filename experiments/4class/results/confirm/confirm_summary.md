# Step 8: is the raw-pixel VQC lead real? (pre-registered confirmation)

Protocol: `PREREGISTRATION_step8.md` (committed before the runs). Test split fixed; train/val re-drawn per seed; every model tuned on validation only; the classical comparator per seed is the weight-matched model with the best validation accuracy. d = VQC minus comparator, in percentage points.

## Primary result (hard subset, 4x4, seeds 100-119, n = 20): **NOT CONFIRMED**

* VQC 51.66 ± 0.98 %, comparator 51.68 ± 1.04 %
* d: mean -0.02 pp, median +0.25 pp, 95 % bootstrap CI [-0.51, +0.43], VQC ahead on 11/20 seeds
* Wilcoxon signed-rank p = 0.751 (pre-registered test); paired t p = 0.94; McNemar on pooled test predictions p = 0.951 (VQC-only correct 3351, comparator-only 3357)
* Comparator picked on validation: cnn 20

## All configurations

| config | n | VQC | comparator | d mean [95% CI] | ahead | Wilcoxon p | Holm p | RBF SVM | MLP-64 |
|---|---|---|---|---|---|---|---|---|---|
| hard 4x4 | 20 | 51.66 ± 0.98 | 51.68 ± 1.04 | -0.02 [-0.51, +0.43] | 11/20 | 0.751 | (primary) | 53.16 | 53.77 |
| hard 6x6 | 10 | 50.76 ± 1.18 | 52.13 ± 1.09 | -1.37 [-2.43, -0.30] | 3/10 | 0.0645 | 0.0645 | 54.16 | 53.54 |
| hard 8x8 | 10 | 49.43 ± 1.06 | 57.51 ± 0.88 | -8.08 [-8.97, -7.22] | 0/10 | 0.00195 | 0.0117 | 54.43 | 53.63 |
| median 4x4 | 10 | 66.35 ± 1.05 | 69.07 ± 0.67 | -2.72 [-3.58, -1.96] | 0/10 | 0.00195 | 0.0117 | 69.66 | 69.92 |
| easy 4x4 | 10 | 69.49 ± 0.54 | 77.93 ± 1.05 | -8.44 [-9.37, -7.59] | 0/10 | 0.00195 | 0.0117 | 72.35 | 78.67 |
| randA 4x4 | 10 | 68.26 ± 0.52 | 72.94 ± 0.77 | -4.68 [-5.32, -4.10] | 0/10 | 0.00195 | 0.0117 | 69.72 | 73.36 |
| randB 4x4 | 10 | 65.92 ± 0.81 | 70.98 ± 0.68 | -5.06 [-5.37, -4.74] | 0/10 | 0.00195 | 0.0117 | 67.83 | 71.74 |

## Every model, mean ± std test accuracy (%)

| config | 8-qubit VQC | MLP tanh | MLP ReLU | cos/sin net | small CNN | MLP 64 hidden (unmatched) | RBF SVM (unmatched) | logistic regression |
|---|---|---|---|---|---|---|---|---|
| hard4 | 51.66 ± 0.98 | 48.49 ± 1.08 | 48.52 ± 0.87 | 47.77 ± 1.10 | 51.68 ± 1.04 | 53.77 ± 1.00 | 53.16 ± 1.48 | 43.29 ± 0.48 |
| hard6 | 50.76 ± 1.18 | 45.50 ± 0.92 | 45.62 ± 0.89 | 46.46 ± 0.87 | 52.13 ± 1.09 | 53.54 ± 1.00 | 54.16 ± 0.52 | 42.98 ± 0.52 |
| hard8 | 49.43 ± 1.06 | 43.88 ± 0.60 | 44.80 ± 0.69 | 46.55 ± 0.68 | 57.51 ± 0.88 | 53.63 ± 0.95 | 54.43 ± 0.87 | 42.83 ± 0.38 |
| median4 | 66.35 ± 1.05 | 63.88 ± 0.90 | 64.61 ± 0.72 | 64.04 ± 0.97 | 69.07 ± 0.67 | 69.92 ± 0.58 | 69.66 ± 0.47 | 59.19 ± 0.49 |
| easy4 | 69.49 ± 0.54 | 68.32 ± 0.78 | 71.10 ± 1.75 | 64.75 ± 0.89 | 77.93 ± 1.05 | 78.67 ± 0.65 | 72.35 ± 0.38 | 53.03 ± 0.93 |
| randA4 | 68.26 ± 0.52 | 67.08 ± 1.65 | 68.48 ± 2.30 | 64.82 ± 1.46 | 72.94 ± 0.77 | 73.36 ± 0.41 | 69.72 ± 0.44 | 54.93 ± 0.29 |
| randB4 | 65.92 ± 0.81 | 63.19 ± 0.76 | 65.91 ± 1.38 | 61.69 ± 1.56 | 70.98 ± 0.68 | 71.74 ± 0.78 | 67.83 ± 0.40 | 50.81 ± 0.34 |

Weights per model: hard4: vqc 124, mlp_tanh 130, mlp_relu 130, cossin 131, cnn 134, mlp64_relu 1348; hard6: vqc 144, mlp_tanh 127, mlp_relu 127, cossin 117, cnn 134, mlp64_relu 2628; hard8: vqc 172, mlp_tanh 142, mlp_relu 142, cossin 201, cnn 160, mlp64_relu 4420; median4: vqc 124, mlp_tanh 130, mlp_relu 130, cossin 131, cnn 134, mlp64_relu 1348; easy4: vqc 124, mlp_tanh 130, mlp_relu 130, cossin 131, cnn 134, mlp64_relu 1348; randA4: vqc 124, mlp_tanh 130, mlp_relu 130, cossin 131, cnn 134, mlp64_relu 1348; randB4: vqc 124, mlp_tanh 130, mlp_relu 130, cossin 131, cnn 134, mlp64_relu 1348

## Under IBM noise (hard 4x4, descriptive)

Noise model from the fake_kingston calibration snapshot for the physical qubits the transpiler picks ([88, 97, 108, 109, 110, 91, 90, 89]). The 8-qubit CNOT ring is not native on heavy-hex, so routing turns 24 CNOTs into 60 CZs on 12 qubits; circuit duration 6.1 us; 4096 shots per image. 'x2' doubles every error rate (our Kingston/Fez runs lost about 2x what calibration predicted). Gain correction rescales each <Z_i> by a factor fitted on 200 validation images (a calibration run); it uses no test data.

| setting | test accuracy (%) | drop vs noiseless (pp) |
|---|---|---|
| noiseless (exact <Z>) | 51.66 ± 0.98 | +0.00 |
| shot noise only | 51.36 ± 0.83 | -0.30 |
| Kingston noise x1 | 38.56 ± 2.05 | -13.10 |
| Kingston x1 + gain correction | 50.98 ± 0.82 | -0.68 |
| Kingston noise x2 | 29.03 ± 0.89 | -22.64 |
| Kingston x2 + gain correction | 48.95 ± 1.33 | -2.72 |

<Z> magnitudes shrink to 0.66 (x1) and 0.46 (x2) of their noiseless size. n = 20 trained VQCs.
Best weight-matched classical model on the same task: 51.68 %.
