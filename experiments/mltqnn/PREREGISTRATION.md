# Does the EuroSAT gain of MLTQNN come from its quantum circuit? Test plan

Written before any tuning, and before any of our networks was scored on a test image.

## The claim

Fan et al., "Multitask learning for Earth observation data classification with hybrid quantum network" ([arXiv 2601.22195](https://arxiv.org/abs/2601.22195), January 2026). A small network turns each of
64 picture parts into nine numbers, a 12-qubit circuit turns these into 64 features, and a linear layer classifies them. On five EuroSAT classes, over three runs:

| Training images | Their circuit | Same network with two classical convolutions instead | Gap in points |
|---|---|---|---|
| 3,000 | 95.4 ± 0.3 | 91.7 ± 2.4 | 3.7 |
| 300 | 87.0 ± 1.1 | 74.9 ± 2.1 | 12.1 |

The first of the two classical convolutions has only two kernels, so the whole picture passes through two channels. In an earlier paper of the same group, nine kernels instead of two closed 56 to 78% of
the gap on three other datasets. The EuroSAT paper does not report that comparison, nor a network with nothing in the circuit's place, nor a circuit without its trained entangling gates.

## Questions

1. Does the gain over their classical network hold with more runs?
2. Does it hold against a classical block of the same size without the narrow layer?

## Setup

- **Data:** EuroSAT RGB, 64 x 64, classes Forest, Industrial, Residential, River and SeaLake, prepared as in their code. 700 images per class are set aside for testing. Each seed draws its own 3,000 training
  and 1,000 validation images from the rest. The small setting uses 300 of the same 3,000. Their exact 5,000 images are not published.
- **Network and training:** theirs. Second task of rebuilding the picture (weight alpha), Adam, batches of 50, at most 200 epochs, stop after 10 epochs without a lower validation loss, keep the epoch with
  the lowest one. Circuits are computed exactly, without shots or hardware noise, as in the paper. The code is our own, because theirs has no licence.
- **Within a seed,** all blocks see the same images in the same order and start from the same encoder and decoder.

| Block | Trained weights | What it is |
|---|---|---|
| `quantum` | 198 | Their circuit |
| `narrow` | 218 | Their classical counterpart, 2 and 16 kernels |
| `separable` | 205 | The same two steps, but one 2 x 2 kernel for each of the nine channels, then 16 mixtures of them |
| `factorised` | 192 | Weights for whole rows, whole columns and channels, then ReLU |
| `wide` | 925 | As `narrow`, with 9 and 16 kernels |
| `nothing` | 0 | The nine numbers averaged over each quarter of the picture |
| `cosine` | 0 | The same after a fixed cosine and sine |
| `no_entangling` | 54 | The circuit without the CZ gates and without its trained controlled gates. Loading the picture still entangles |
| `untrained` | 0 | The circuit with random, fixed angles |

- **Tuning** on validation images only, seeds 900-902, separately for each block and training size: learning rate 0.003, 0.01 or 0.03 and alpha 1, 5 or 10. Nine settings for every block. The setting with
  the highest mean validation accuracy is used. Theirs (0.01 and 5) is among them.
- **The same-size block** in the tests is `separable` or `factorised`, whichever has the higher validation accuracy with its best settings, averaged over both training sizes. The circuit's design was also
  chosen among several by its authors.

## Primary tests

20 seeds (0-19), test images scored once per run. Paired two-sided Wilcoxon tests, Holm-corrected over the four at 0.05, with 95% bootstrap intervals.

| | 3,000 images | 300 images |
|---|---|---|
| `quantum` minus `narrow` | 1 | 2 |
| `quantum` minus the same-size block | 3 | 4 |

- **"The published gain replicates"** at a training size if test 1 or 2 is significantly positive.
- **"The gain survives a fair comparison"** at a training size only if test 3 or 4 is significantly positive. Our paper then has to say so, and its conclusion has to change.
- **"No practical difference"** from the same-size block is supported if the interval of test 3 or 4 lies within ±1 point.
- Anything else is inconclusive and will be reported as such.

## Secondary, descriptive

- Every block at both sizes, with `nothing`, `cosine` and `wide` next to any gain that survives.
- `quantum` minus `no_entangling` and minus `untrained`: what the trained gates add.
- `quantum` and `narrow` with the paper's own settings, if tuning picks others.
- How often `narrow` ends far below its own median, since their classical network varied by 2.4 points.

## Known before writing this

- The authors' three saved EuroSAT networks score 96.0, 95.5 and 90.0% in our code on 4,000 images that are never used as test images here, against 95.6, 95.1 and 88.2% in their logs
  (`check_weights.py`). So the circuit and the network are the same as theirs.
- One trial run of `narrow` with 300 images, seed 900 and the paper's settings: 76.3% on validation images. No other network has been trained.
