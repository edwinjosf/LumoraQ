# QMC-Net on EuroSAT: test plan

Written before any image of a test split was scored.

## Claim under test

Hossain, Patel and Banerjee, "QMC-Net: Data-Aware Quantum Representations for Remote Sensing Image Classification"
(arXiv 2604.11817). Six channels (R, G, B, NDVI, EVI, local entropy) are cut into 8 x 8 patches. Each patch goes through a
linear layer, a circuit designed for its channel, an attention head and a small classifier. The paper reports 93.80% on
EuroSAT with 8.9k classical and 543 quantum parameters. Removing the circuits gives 84.54%, "confirming the significant
contribution of quantum feature extractors". One generic circuit for all channels gives at most 92.04%. All are single runs.

Without the circuits, the patch encoder is only a linear layer. The 9-point gain could therefore come from adding *any*
nonlinear step to it. The paper has no such classical control. This study adds it.

## Setup

- Architecture: rebuilt from the text and Fig. 2 and 3. The rebuilt model has 8,853 classical weights (paper: 8.9k), 543
  circuit angles (paper: 543) and 21,285 classical weights with the residual block (paper: 21.3k).
- Recipe, from the paper: Adam, learning rate 0.0005, batch 128, 100 epochs, cross-entropy, no tuning of any model.
- Not stated in the paper, chosen here: dropout 0.3, RX angle embedding (the PennyLane default), one RZZ angle per layer in the
  entropy circuit (needed to reach 543), uniform initial angles, input scaling, and scoring the last epoch.
- Every seed has its own stratified 70/15/15 split, initial weights and batch order, shared by all models.
- Circuits are simulated exactly, without shots or hardware noise.

Encoder blocks compared (`models.py`): `qmc` (543 angles), `dense` (classical two-layer block, 530 weights, no band's block
larger than its circuit), `noent` (the circuits without multi-qubit gates, which is classically trivial), `cos` (cosine, no
weights), `none` (the paper's ablation), `realamp` (one generic circuit for all bands). `cnn` is a separate 8,258-weight network.

## Primary tests (10 seeds, 0-9)

Test accuracy at epoch 100, paired by seed, two-sided Wilcoxon signed-rank tests, Holm-corrected over the two at 0.05, with 95%
bootstrap intervals.

1. qmc minus none: does the paper's ablation gap replicate?
2. qmc minus dense: do the circuits beat a classical block of the same size?

The claim that the gain comes from the *quantum* feature extractors is **supported** if test 2 is significantly positive. It is
**not supported** if test 2 is not significant or is negative, whatever test 1 shows.

## Secondary, descriptive

- qmc against noent and cos (10 seeds), and cnn (10 seeds).
- Band-specific against generic circuits: qmc against realamp (5 seeds).
- With the residual block: qmc+res against dense+res (5 seeds).
- The same comparisons at the epoch with the best validation accuracy.

## Known before writing this

Input scaling was chosen on the validation split of a separate seed (900). Three scalings were tried (`data.py`). Standardized
channels were best for the quantum model (87.6% after 10 epochs, against 83.6% and 80.5%) and for the classical blocks, and give
training curves close to the paper's. During this step `dense` reached about 93.5% and `cos` 92.4% on validation after 100 epochs,
and `none` 86.6%. The quantum model had not been trained past 20 epochs.
