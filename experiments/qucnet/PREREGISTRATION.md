# QuCNet on EuroSAT: test plan

Written before any image of a test split was scored.

## Claim under test

Komal et al., "QuCNet: Quantum Deep Learning Driven Multi-Circuit Network for Remote Sensing Image Classification" (CVPR 2026).
A small convolutional encoder turns an image into 64 numbers. Sixteen 4-qubit circuits turn these into 256 outcome
probabilities, and a linear layer classifies them. The paper reports 97.56% on EuroSAT, against 96.78% without the circuits, a gain of
0.78 points. We found no seeds or spread for the EuroSAT numbers, and no classical block of the circuits' size.

**Sources.** The PDF of the main paper could not be downloaded. The model and recipe come from the supplement, the authors' poster and
a third-party summary of the paper (papernotes.org), which gives the EuroSAT ablation numbers. The authors' repository does not hold any code yet.

## Setup

- Architecture: three residual blocks (3-16-32-64 channels), global average, tanh times pi, circuits, linear layer. The poster gives
  78,106 weights with circuits and 78,042 without, for ten classes. The rebuilt models have exactly these counts.
- Circuits: H, RZ(feature), RX, CNOT chain, RX, CNOT chain, RX, RY on four qubits, all 16 outcome probabilities as output. Four sets of 16
  angles are shared in turn by the 16 circuits. Simulated exactly, without shots or hardware noise.
- From the paper: 80/20 stratified split, Adam at 0.001 with cosine decay, cross-entropy, pixels scaled to [0, 1].
- **Different from the paper: 50 epochs instead of 200**, because this runs on four CPU cores. A 200-epoch check is listed below.
- Not stated in our sources, chosen here: batch size 64, native 64 x 64 images, no augmentation, uniform initial angles, scoring the last epoch.
- Every seed has its own split, initial weights and batch order, shared by all models.

Between the 64 features and the linear layer (`models.py`):

- `qucnet`: the circuits, 64 angles.
- `trig`: a classical block with 64 weights and the same sharing pattern: a 4 x 4 matrix per group of four features, then sines and cosines.
- `tile`: circuits removed. The 64 features are repeated four times, because the poster's count implies 256 inputs to the linear layer.
- `noent`: the circuits without CNOTs, which is classically trivial.
- `linear`: circuits removed, the 64 features go straight to a smaller linear layer (76,122 weights).

## Primary tests (10 seeds, 0-9)

Test accuracy at the last epoch, paired by seed, two-sided Wilcoxon signed-rank tests, Holm-corrected over the two at 0.05, with 95% bootstrap intervals.

1. qucnet minus tile: does the paper's ablation gap replicate?
2. qucnet minus trig: do the circuits beat a classical block of the same size?

The claim that the *quantum* circuits improve accuracy is **supported** if both tests are significantly positive. It is **not supported** if either
is not. If only test 1 is positive, the gain comes from having some block there, not from it being quantum.

## Secondary, descriptive

- qucnet against noent and linear (10 seeds).
- 200 epochs, qucnet and tile, seeds 0 and 1.
- The best epoch picked on the test images, to show how much that habit would add. It is not used for any conclusion.

## Known before writing this

Trial runs used a separate seed (900), 7/8 of its training images for training and 1/8 for validation, 30 epochs, one run per model. Those images
also occur in the test splits of the other seeds, which each draw their own.

| Validation accuracy (%) | No augmentation | Flips and turns |
|---|---|---|
| qucnet | 96.52 | 95.96 |
| trig | 95.96 | |
| two other classical blocks (coins, rect) | 95.78, 95.22 | 95.22 (coins) |
| noent | 95.44 | 95.96 |
| tile | 96.33 | 96.52 |
| the same with 2 x 2 pooled features (grid) | 96.22 | 96.41 |
| linear | 96.74 | 96.07 |

No augmentation was chosen because our sources mention none and the quantum model did better without it. `trig` was chosen as the best of three
same-size classical blocks, and `tile` as the better of two ways to reach the poster's count. The quantum model was ahead of all three classical blocks here.
