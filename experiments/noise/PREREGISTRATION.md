# Chip noise on the trained circuits: test plan

Written before any test image was scored with a noisy circuit.

## Questions

All EuroSAT circuits compared with classical blocks in this repository were simulated without noise, except the raw-pixel circuit of `experiments/4class`. The paper draft says that this
"can only favour the circuits". That was never tested for the circuit heads.

1. How much accuracy do the trained circuits lose on a chip with today's error rates?
2. Does noise change the comparison with a classical block of the same size?

## Setup

- **Models:** the circuit heads of the two 16-qubit studies, on EuroSAT (10 classes) and RESISC45 (45 classes), with their chosen settings and seeds 0 to 9. The weights were not saved, so each
  head is trained again in the same way, and must give the test accuracy saved in its study. Nothing is tuned here, and no model is trained with noise.
- **Under test:** the 16-qubit CZ circuit, as in both studies. Also run: CZ at 4 and 8, the same without entanglement at 4, 8 and 16, and the CNOT circuit at 4 and 8.
- **Chip:** the calibration data of `ibm_kingston` that ships with Qiskit (FakeKingston, 15 April 2026). Nothing is sent to IBM. Each circuit is fitted to the chip 100 times and the version with the
  lowest expected error is kept. The last entangling ring is left out, because it only relabels the measured bits. `cz_full` keeps it, as a check.
- **Noise:** T1 and T2 decay during gates and waits, a depolarising error that brings each gate to its reported error rate, and readout errors, each for the qubits used. Not included: crosstalk, drift, and
  errors that add up in one direction.
- **Noise levels:** all error rates times 1, 2, 5 and 10. **Level 2 is the main one**, because our own runs on `ibm_kingston` and `ibm_fez` in December lost about twice the signal that the calibration data
  predicts (`experiments/4class/step8_noise.py`).
- **Shots:** 4,096 per image.
- **Correction:** one straight line per output, fitted on 200 validation images sent through the same noisy chip. Accuracy is reported with and without it. The main tests use it, as anyone running these circuits would.

## Primary tests

16-qubit CZ circuit at noise level 2, corrected, 10 seeds. Paired two-sided Wilcoxon tests, Holm-corrected over the four at 0.05, with 95% bootstrap intervals.

| | EuroSAT | RESISC45 |
|---|---|---|
| Noisy minus the same circuit without noise | 1 | 2 |
| Noisy minus the classical block of the same size | 3 | 4 |

- **"Noise costs accuracy"** is supported for a dataset if test 1 or 2 is significantly negative.
- **"Noise makes no practical difference"** is supported for a dataset if the interval of test 1 or 2 lies within ±0.5 points.
- **The paper's sentence is contradicted** if any of the four is significantly positive.

## Secondary, descriptive

- Every circuit, width and noise level, with and without the correction, and with shots only.
- What entanglement costs under noise: CZ minus the version without entanglement, at each level.
- `cz_full` against `cz`.

## Known before writing this

- The noise-free test accuracy of every model here. On both datasets the 16-qubit CZ circuit is level with the classical block.
- One trial run per model with tuning seed 900 on validation images (`results/pilot.json`). At level 2, corrected, the 16-qubit CZ circuit was within 0.1 points of its noise-free score on both datasets. The CNOT
  circuits lost more, up to 3 points. So we expect tests 1 and 2 to show little or no loss.
- The raw-pixel circuit of `experiments/4class` (8 qubits, three CNOT rings) fell from 51.7% to 29.0% at level 2, and to 49.0% with a correction.
- `run.py` draws the shots of each output separately, while a chip reads all qubits at once. On validation images this changed accuracy by at most 0.3 points (`check_shots.py`).
