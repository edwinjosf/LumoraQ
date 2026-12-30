# Does chip noise change our results?

**Not for the 16-qubit circuit.** With twice the error rates of an IBM Heron chip and a simple correction, it scores 96.22% on EuroSAT and 74.36% on RESISC45, against 96.23 and 74.37 without noise. It
stays level with a classical block of the same size. The older CNOT circuits lose more, up to 3.9 points at that level.

The noise is simulated from a real chip's calibration data. Nothing was run on a chip.

## The question

All our circuit heads were compared with classical blocks in noise-free simulation. The paper draft says that this "can only favour the circuits", which had not been tested for them. The models here are the
trained heads of the [EuroSAT](../qubits16/REPORT.md) and RESISC45 (`experiments/resisc45`, branch `exp/qubits16-resisc45`) 16-qubit studies, with the same settings and seeds. The plan was committed
before any test image was scored with noise ([PREREGISTRATION.md](PREREGISTRATION.md)).

**Noise level 1** is the calibration data of `ibm_kingston` of 15 April 2026. **Level 2** doubles every error rate and is the main one, because our own runs on two IBM chips lost about twice the signal that the
calibration data predicts. **The correction** is one straight line per output, fitted on 200 validation images sent through the same noisy chip.

## Main result: 16-qubit CZ circuit, level 2, corrected, 10 seeds

| Pre-registered test | Difference in points (95% CI) | Seeds ahead | Holm-corrected p |
|---|---|---|---|
| EuroSAT: noisy minus the same circuit without noise | -0.01 (-0.04, +0.01) | 2 of 10 | 1.0 |
| RESISC45: noisy minus the same circuit without noise | -0.01 (-0.09, +0.07) | 4 of 10 | 1.0 |
| EuroSAT: noisy minus the classical block of the same size | +0.02 (-0.06, +0.10) | 6 of 10 | 1.0 |
| RESISC45: noisy minus the classical block of the same size | -0.05 (-0.37, +0.30) | 4 of 10 | 1.0 |

Under the rules of the plan:

- **"Noise makes no practical difference" is supported on both datasets.** Both intervals lie well within ±0.5 points.
- **"Noise costs accuracy" is not supported** for this circuit.
- **The paper's sentence is not contradicted.** Noise gave no circuit an average gain of more than 0.05 points, at any level.

## Other circuits and noise levels

![Accuracy against noise level](results/noise_levels.png)

*Mean test accuracy over 10 seeds. The classical block of the same size scores 96.20 and 74.41, so it would lie on the solid blue line.*

| Change from no noise, in points | EuroSAT, level 2 | corrected | RESISC45, level 2 | corrected |
|---|---|---|---|---|
| CZ circuit, 16 qubits | -0.03 | -0.01 | -0.33 | -0.01 |
| The same, with its last ring run on the chip | -0.04 | -0.02 | -0.68 | -0.04 |
| No entanglement, 16 qubits | 0.00 | 0.00 | -0.05 | +0.05 |
| CNOT circuit, 4 qubits | -0.53 | -0.19 | -1.98 | -1.35 |
| CNOT circuit, 8 qubits | -0.82 | -0.15 | -12.83 | -3.92 |

- **The CZ circuit survives far worse chips.** At ten times the error rates it still loses only 0.05 and 0.11 points once corrected. Without the correction it loses 0.5 on EuroSAT and 12.9 on RESISC45.
- **The CNOT circuit does not.** Each of its outputs is a product of several qubits' values, so their errors multiply, while a CZ output depends on three qubits. On RESISC45 it already loses 1.9 points from
  reading each circuit a finite number of times (4,096).
- **Entanglement buys nothing under noise either.** The CZ circuit minus the version without entanglement is -0.02 points on EuroSAT and -0.03 on RESISC45 at 16 qubits and level 2.
- **The last ring can be skipped.** It only relabels the measured bits. Leaving it out cuts the 16-qubit circuit from 69 two-qubit gates to 29.

## What this means

The noise-free comparisons of these heads were fair: noise would not have changed their outcome. It also shows how little these circuits ask of a chip. They are shallow, each output depends on
few qubits, and a short formula gives the same numbers.

## Limits

- **Simulated noise, not a chip.** Crosstalk, drift and errors that add up in one direction are not included. Doubling the error rates is a rough stand-in for them.
- **Only our own circuit heads.** The circuits of the four published claims (Sebastianelli, QMC-Net, QuCNet, Bui and Vo) were not tested with noise.
- The models were trained without noise. Training with noise was not tried.
- The correction needs 200 images with known noise-free outputs. That is easy here only because the circuits can be simulated.
- The CNOT circuit was not run at 16 qubits, where the exact calculation becomes too large.
- The shots of each output are drawn separately, while a chip reads all qubits at once. On validation images this changed accuracy by at most 0.3 points ([results/check_shots.json](results/check_shots.json)).
- One chip, one calibration date, one split per dataset. The test images were already used in the two earlier studies.

## Reproducing

```bash
python compile.py       # only to refit the circuits to the chip; needs qiskit and qiskit-ibm-runtime
python run.py final     # 4 minutes on 6 cores of an Apple M4; needs the saved features of both studies
python analyse.py
pytest test_noise.py    # with qiskit-aer installed, also compares the simulator with density matrices
```

The simulator reproduces Qiskit Aer's noise for every gate used, and its outputs match Aer's density matrices to 1e-6: all outputs at 4 and 8 qubits, and 10 of the 16 at 16 qubits.
All tables: [results/summary.md](results/summary.md).
