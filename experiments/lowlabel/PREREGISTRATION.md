# Low-label quantum heads on EuroSAT: test plan

Written before any run was scored on the test split. Hyper-parameters come from validation images only.

## Claim under test

Bui and Vo, "Generalization Behavior of Variational Quantum Heads in Extreme Low-Label Multispectral
Classification", ECIS 2026 (doi 10.1109/ECIS69634.2026.11604456). A pretrained ResNet50 is combined with a
fully connected head, a parameter-matched classical head, and 4- and 8-qubit variational heads, using 30, 20,
10 and 5% of the training labels and three seeds. The 8-qubit head is reported to gain up to 2.3 points at
10% and 4.3 points at 5%, with smaller generalization gaps. The authors do not claim a computational advantage.

Only the abstract could be read. This is therefore a re-creation, not a re-run. Not stated in the abstract and
chosen here: bands (we use RGB), input size, whether the backbone is frozen, circuit ansatz and depth,
projection, optimiser, epochs, split, and which baseline the 4.3 points refer to.

## Setup

- Split: the project's fixed stratified 70/15/15 split. A label fraction is a stratified random draw from the
  18,900 training images (5% = 947 images). Draws 0-19 are used for the final runs, 900-902 only for tuning.
- Backbone: ResNet50, original 2015 ImageNet weights, frozen, features at 64 px (native) and 224 px (upsampled).
- Heads: see `heads.py`. The circuit and the dense block of the matched head have 72 weights each (8 units)
  or 36 each (4 units); everything else in the two models is identical.
- Training: 50 epochs, batch 32, AdamW with cosine decay, last epoch kept (no early stopping).
- Tuning: 16 settings per head, label fraction and feature set (learning rate, weight decay, and a learning-rate
  factor for the layers after the projection), 3 draws each, scored on the validation split.
  The validation split is larger than a real low-label user would have; this applies to all heads equally.
- Within a draw, all heads see the same labelled images in the same order.

## Primary tests (5% labels, 20 draws)

vqc8 minus tanh8 (matched classical) and vqc8 minus fc (standard head), at 64 px and at 224 px: four paired
two-sided Wilcoxon signed-rank tests, Holm-corrected at 0.05, with 95% bootstrap intervals.

- The claim is **supported** at an input size if vqc8 is significantly ahead of both baselines there.
- It is **not supported** otherwise, and a gain of 4.3 points is **excluded** in this setup if the upper end
  of the interval is below 4.3.

## Secondary, descriptive

- The same comparisons at 10, 20 and 30%, and the 4-qubit pair.
- Generalization gap (accuracy on the labelled images minus test accuracy).
- Ablations at 5%: no entanglement, no middle block, ReLU matched head, two other circuits.
- Other ImageNet weights (timm a1, 224 px), and one untuned recipe shared by all heads.
- Fine-tuning the whole backbone at 5% (64 px, 10 draws; vqc8, tanh8, fc).
- How often three draws, picked from our 20, would show a lead of at least 2.3 or 4.3 points by chance.

## Known before writing this

Validation runs used to set up the training recipe showed that the circuit head trains poorly without
BatchNorm before the angles and without a larger learning rate after the projection. Both were added as options
for every bottleneck head. On validation at 5% the circuit head was then behind both baselines at 64 and
224 px. Training it for 25 to 200 epochs instead of 50 changed its validation accuracy by at most 1.5 points
and did not close the gap (`check_epochs.py`).
