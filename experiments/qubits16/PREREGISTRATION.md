# From 4 to 8 to 16 qubits on EuroSAT: test plan

Written before any image of the test split was scored in this study, and before tuning.

## Questions

In June 2026 the hybrid with 8 qubits beat the one with 4, and 16 qubits was left as future work.

1. Does accuracy keep improving when the circuit grows from 8 to 16 qubits?
2. If so, is it the circuit, or only the wider layer in front of it? More qubits also means more numbers passed to the classifier.

## Setup

- Data: EuroSAT RGB, all 10 classes, the project's fixed stratified 70/15/15 split.
- Backbone: the 10-class CNN and recipe of `experiments/4class`, retrained (`features.py`) and frozen. All heads use the same features.
- Head: Linear(256 to w), BatchNorm, tanh, scaling to an angle, middle block, Linear(w to 10), with w = 4, 8 and 16.
- Training: that study's recipe (AdamW, OneCycle, 20 epochs, batch 256, flips and turns, best validation epoch).
- Within a seed, all blocks of a width start from the same outer layers and see the same batches.

| Block | What it is | Weights |
|---|---|---|
| `cz` | RY encoding, two layers of RX and a CZ ring. **The 16-qubit model under test** | 2w |
| `cnot` | The same with CNOT rings (BasicEntanglerLayers), used for the published 4- and 8-qubit results | 2w |
| `noent` | The same without rings | 2w |
| `matched` | tanh(a x_i + b x_(i+1)), classical, same number of weights | 2w |
| `dense` | Linear(w to w) and tanh, the classical head of the 4-class study | w(w+1) |
| `none` | No middle block | 0 |
| `linear` | Reference: one linear layer from 256 features to 10 classes | |

`cz` is the model under test because the signal of the `cnot` circuit fades with size: at 16 qubits and random angles its outputs are about 1e-5.

**Tuning** uses validation images only, with seeds 900-902: four learning rates and three encodings for every block, and two ways to set the
initial angles for the circuits. The circuits therefore get 24 settings and the classical blocks 12. The encodings map tanh to
[-1, 1], [-pi/2, pi/2] or [0, pi]. The last one is included because two of the circuits depend on each input only through its cosine, so
with the symmetric encodings they cannot tell x from -x.

Circuits are computed exactly, without shots or hardware noise (`heads.py`, checked against PennyLane in `test_heads.py`).

## Primary tests (10 seeds, 0-9)

Test accuracy, paired by seed, two-sided Wilcoxon signed-rank tests, Holm-corrected over the three at 0.05, with 95% bootstrap intervals.

1. `cz` at 16 minus `cz` at 8
2. `cz` at 16 minus `matched` at 16
3. `cz` at 16 minus `none` at 16

- **More qubits help** if test 1 is significantly positive.
- **The circuit helps** only if tests 2 and 3 are both significantly positive. If test 1 is positive but these are not, the gain comes from the wider layer.

## Secondary, descriptive

- Every block at every width, and the gain from 8 to 16 for `none` next to that for `cz`.
- `cz` against `cnot`, `noent` and `dense` at 16, and against `linear`.
- The effect of the encoding, from the tuning runs.

## Known before writing this

- Exploratory runs on validation images, with another backbone, the headline learning rate and 3,200 training images: at 16 qubits `cz` 64%, `cnot` 35%,
  no block 90% (3 seeds).
- With two layers the `cz` circuit equals a short formula in cosines of its inputs, at any number of qubits. It can be evaluated without a quantum computer
  or a simulator, so no result here could be a computational advantage.
- The backbone was still training when this was written. Other studies in this repository have used the same test split.
