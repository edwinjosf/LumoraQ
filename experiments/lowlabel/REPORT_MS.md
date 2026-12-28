# The low-label quantum gain, re-tested with the paper's own setup

**It does not appear.** Bui and Vo (ECIS 2026) report that, with 5% of the EuroSAT training labels, an 8-qubit head beats a
two-layer classical head by 4.3 points and a classical head of the same size by 2.4. Following their full text, over 10 label
draws, our 8-qubit head was behind the two-layer head in every draw and level with the same-size head at best.

This is a **close re-creation, not an exact replication**: the paper does not describe its circuit (see "What we had to choose").
It replaces the abstract-only study in [REPORT.md](REPORT.md) as the main evidence. The plan was pushed before any test image was
scored ([PREREGISTRATION_MS.md](PREREGISTRATION_MS.md)).

## Main result: 5% of the labels (947 images), test accuracy (%)

| | 8 qubits | Two-layer classical | Same-size classical |
|---|---|---|---|
| Paper, 3 seeds | 91.5 | 87.2 | 89.1 |
| Ours, stated recipe, 10 draws | 74.16 ± 7.73 | 89.77 ± 0.73 | 72.86 ± 20.59 |
| Ours, recipe that suits the circuit, 10 draws | 88.60 ± 0.42 | 89.77 ± 0.73 | 88.93 ± 0.78 |

| 8 qubits minus | Recipe | Difference (95% CI) | Draws ahead | Holm p | Reported |
|---|---|---|---|---|---|
| Two-layer | Stated | -15.60 (-20.33, -10.78) | 0 of 10 | 0.008 | +4.3 |
| Same size | Stated | +1.30 (-11.37, +16.74) | 4 of 10 | 0.85 | +2.4 |
| Two-layer | Suits the circuit | -1.17 (-1.70, -0.73) | 0 of 10 | 0.008 | +4.3 |
| Same size | Suits the circuit | -0.33 (-0.70, +0.05) | 3 of 10 | 0.27 | +2.4 |

Under the pre-registered rule the claim is not supported in either recipe. The reported gains are excluded in three of the four
comparisons. The exception is the same-size comparison under the stated recipe, where results vary too much to exclude anything.

## What explains the gap to the paper

**The stated recipe barely trains the small heads.** Every weight gets a learning rate of 1e-4, and 5% of the labels give at most
750 update steps. The circuit's angles can hardly move, so the 8-qubit head does not even fit its labelled images. The same-size
classical head is erratic too: it ranges from 26% to 90% between draws. The large head trains normally (89.8%, against 87.2% in
the paper), so the rebuilt network itself works.

**Three seeds are not enough in that regime.** Of the 120 ways to pick three of our ten draws, 39% show the 8-qubit head at least
2.4 points ahead of the same-size head under the stated recipe, although there is no reliable difference. We cannot tell whether
this happened in the paper, which prints no spread. It does not explain the 4.3 points against the two-layer head: no pick of
three draws puts the 8-qubit head ahead there.

**Once the circuit trains, it adds nothing.** With normalised inputs and a head trained 100 times faster than the backbone, the
8-qubit head reaches 88.6%. Without entanglement it gets 89.06 ± 0.37. The 4-qubit head gets 84.41 ± 3.65, against 90.0 in the paper.

**The generalization gap** (running training accuracy minus test accuracy, as the paper defines it) is about the same for all heads
that train: 9.8 points for the two-layer head, 10.2 for the same-size head and 10.0 for 8 qubits. The paper reports 11.7, 8.9 and 6.2.
Under the stated recipe the 8-qubit gap is smaller (7.2), but only because that head fits its training images poorly.

## More labels

![Reported and re-created accuracy](results/ms_reported_vs_ours.png)

*Left: the paper's Table I. Right: our runs with the recipe that suits the circuit (matched head at its best rate). Bars are one
standard deviation over draws.*

| Labels | Draws | 8 qubits | Two-layer | Same size | 8 qubits minus two-layer | 8 qubits minus same size |
|---|---|---|---|---|---|---|
| 10% | 5 | 91.30 ± 0.28 | 91.57 ± 0.36 | 90.83 ± 0.67 | -0.27 (reported +2.3) | +0.46 (reported +1.2) |
| 20% | 3 | 92.50 ± 0.70 | 92.77 ± 0.32 | 92.47 ± 0.34 | -0.27 (reported +0.7) | +0.03 (reported +0.3) |
| 30% | 3 | 93.78 ± 0.48 | 93.51 ± 0.16 | 93.59 ± 0.72 | +0.26 (reported +0.1) | +0.19 (reported +0.4) |

Above 5% the three heads are level within the spread. The 8-qubit head does relatively better with *more* labels, the opposite of
the reported trend. These rows have few draws: they rule out nothing smaller than about a point. At 10% the 8-qubit head leads the
two-layer head by at most 0.5 points in any draw, well short of 2.3. Under the stated recipe at 10% both small heads are still
erratic (81.09 ± 10.43 and 79.96 ± 10.23).

## What follows the paper, and what we had to choose

- **From the paper:** 13 bands standardised with training-split statistics; stratified 70/15/15 split; flips and small rotations;
  pretrained ResNet50 frozen up to the third stage; Adam, learning rate and weight decay 1e-4, batch 64, at most 50 epochs,
  plateau schedule, early stopping, best-validation checkpoint; angle encoding, one-qubit rotations, fixed entangling gates, Pauli
  read-out and a linear output layer.
- **Not in the paper, chosen here:** circuit depth, gates and entangling pattern, angle scaling, hidden width (512) and activation,
  how the first layer takes 13 bands, patience values and rotation range. We piloted 21 settings for the 8-qubit head and 9 for the
  classical heads on validation images ([pilot table](results/ms_pilot/pilot.md)), so the quantum side had more attempts.
- **Our addition:** the second recipe (BatchNorm before the angles, faster head) is not in the paper. We added it because the stated
  one did not train any of our circuits properly.

## Limits

- Our accuracies are not the paper's. At 10 to 30% labels, most of our heads score about 2 points lower (0.5 to 3.1), while our two-layer head
  at 5% scores 2.6 higher. Some undescribed setting therefore differs.
- The authors' circuit or code could behave differently. Only their code would settle why the numbers differ.
- The pilot used two draws, so the best circuit setting may have been missed.
- Results at 10, 20 and 30% use 5, 3 and 3 draws and are descriptive.
- Checkpoints are chosen on the full validation split (4,050 labelled images), as in the paper. A real user with 5% of the labels
  would not have that, for any head.
- Circuits are simulated exactly, without hardware noise.

## Reproducing

`run_ms.sh`, then `ms_analyse.py`. Data: `EuroSATallBands.zip` from huggingface.co/datasets/torchgeo/eurosat. Weights:
huggingface.co/timm/resnet50.tv_in1k. All tables: [results/ms_summary.md](results/ms_summary.md).
