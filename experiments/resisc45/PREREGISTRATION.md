# From 4 to 8 to 16 qubits on a harder task, RESISC45: test plan

Written after the check below and before any circuit was run on this dataset. No test image had been used.

## Why

On EuroSAT, 16 qubits did no better than 8, and no circuit beat the same network without one (`experiments/qubits16`). But there, 8 numbers already did
as well as all 256 features, so no model had anything to gain from 16. RESISC45 has 45 classes instead of 10.

**Check for room to improve, done first** (`headroom.py`, validation images, classical heads only). The rule was set before it ran: go ahead if a linear layer on
all 256 features beats the best 8-wide head by at least 2 points. It does, by 10.7 points (79.45 against 68.75%). On EuroSAT the same gap is 0.07.

## Questions

1. Does accuracy improve when the circuit grows from 8 to 16 qubits, now that there is room?
2. If so, is it the circuit, or only the wider layer in front of it?

## Setup

- Data: RESISC45, 45 classes, resized to 64 x 64, with the public 18,900 / 6,300 / 6,300 split.
- Backbone: the CNN and recipe of `experiments/qubits16`, trained on these images and frozen (80.0% on validation).
- Heads, middle blocks, encodings and training: those of `experiments/qubits16`, with 45 outputs. Widths 4, 8 and 16. `cz` is the model under test.
- Within a seed, all blocks of a width start from the same outer layers and see the same batches.
- **Tuning** on validation images only, seeds 900-902: five learning rates (0.003, 0.01, 0.03, 0.1, 0.3), three encodings, and two ways to set the initial angles for the
  circuits. The circuits therefore get 30 settings and the classical blocks 15. The first study stopped at 0.03. The range is wider here because the narrow heads did best at 0.1,
  the highest rate of the check.
- Circuits are computed exactly, without shots or hardware noise.

## Primary tests (10 seeds, 0-9)

The same three as in the first study. Test accuracy, paired by seed, two-sided Wilcoxon signed-rank tests, Holm-corrected over the three at 0.05, with 95% bootstrap intervals.

1. `cz` at 16 minus `cz` at 8
2. `cz` at 16 minus `matched` at 16
3. `cz` at 16 minus `none` at 16

- **More qubits help** if test 1 is significantly positive.
- **The circuit helps** only if tests 2 and 3 are both significantly positive. If test 1 is positive but these are not, the gain comes from the wider layer.

Test 1 is expected to be positive: in the check, the best classical head gained 8.1 points from 8 to 16 numbers. So tests 2 and 3 decide whether there is anything for the
circuit to claim.

## Secondary, descriptive

- Every block at every width, and the gain from 8 to 16 for `cz` minus the same gain for `none`.
- `cz` against `cnot`, `noent` and `dense` at 16, and against a linear layer on all features.
- The effect of the encoding, from the tuning runs.

## Known before writing this

- The validation scores of the classical heads at 8 and 16 in the check, and everything in the EuroSAT study.
- The `cz` circuit with two layers equals a short formula in cosines, so no result here could be a computational advantage.
