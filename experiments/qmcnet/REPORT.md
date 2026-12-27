# Do QMC-Net's quantum circuits help on EuroSAT?

**No, not beyond what any small nonlinear step gives.** Rebuilt from the paper and run over 10 seeds, QMC-Net scores 92.2%.
Replacing its circuits with a classical block of the same size gives 92.8%, and replacing them with a plain cosine that has no
weights at all gives 92.4%. The paper's large quantum gain appears only when the circuits are removed and nothing takes their place.

## The claim

Hossain, Patel and Banerjee ([arXiv 2604.11817](https://arxiv.org/abs/2604.11817)) turn each EuroSAT image into six channels (R, G,
B, NDVI, EVI, local entropy), cut them into patches, and pass each patch through a linear layer and a circuit designed for its channel.
They report 93.80%, against 84.54% with the circuits removed, "confirming the significant contribution of quantum feature extractors".
These appear to be single runs, since no seeds or spread are given.

With the circuits removed, the patch encoder is only a linear layer. So that ablation cannot tell a quantum effect from the
effect of having any nonlinearity there. This study adds the missing classical controls.

The rebuild has 8,853 classical weights and 543 circuit angles, matching the paper's 8.9k and 543. The plan was pushed before any
test image was scored ([PREREGISTRATION.md](PREREGISTRATION.md)).

## Main result: 10 seeds, the paper's training recipe

| Between the linear layer and the attention head | Extra weights | Test accuracy (%) | Paper (%) |
|---|---|---|---|
| QMC-Net circuits | 543 | 92.22 ± 0.48 | 93.80 |
| Classical block of the same size | 530 | 92.81 ± 0.53 | not tested |
| The same circuits without entangling gates | 414 | 92.99 ± 0.37 | not tested |
| Cosine | 0 | 92.42 ± 0.38 | not tested |
| Nothing (the paper's ablation) | 0 | 85.78 ± 0.47 | 84.54 |

*Mean ± standard deviation over seeds.*

![Test accuracy by encoder block](results/encoder_comparison.png)

| Pre-registered test | Difference in points (95% CI) | Seeds ahead | Holm-corrected p |
|---|---|---|---|
| Circuits minus nothing | +6.44 (+6.06, +6.83) | 10 of 10 | 0.004 |
| Circuits minus classical block | -0.60 (-0.92, -0.27) | 2 of 10 | 0.014 |

The paper's ablation gap replicates, though it is smaller here (6.4 points against 9.3). But the classical block gains 7.0 points over the same
baseline. Under the pre-registered rule, the claim that the gain comes from the quantum circuits is **not supported**.

## Secondary results

- **Entanglement does not help.** Removing every multi-qubit gate raises accuracy by 0.77 points, in 10 of 10 seeds. What remains is
  independent one-qubit rotations, which a classical computer evaluates trivially.
- **The cosine nearly explains the gain.** Encoding a number as an angle and measuring it straight away returns its cosine. That alone is within
  noise of the full circuits (difference -0.20, 95% CI -0.66 to +0.16).
- **Choosing the epoch by validation accuracy** instead of taking the last one does not change the picture (-0.52 against the classical block).

- **Tailoring circuits to bands makes no difference here.** The paper's central idea is a circuit designed for each channel, reported as 1.8 points better
  than the best generic one. In 5 seeds the two tie (92.44 for the generic circuit, difference -0.03, 95% CI -0.55 to +0.54).
- **A small ordinary CNN does better.** With 8,258 weights in total, fewer than QMC-Net, it reaches 93.52 ± 0.39 (10 seeds, ahead in all 10).
- **The residual version does not replicate.** The paper reports 94.69%, an improvement of 0.9 points. Here it overfits (about 99% on training images) and
  drops to 90.29 (5 seeds). The classical block with the same residual layer gets 91.83 and is ahead in 5 of 5 seeds.
- **A gentler start does not rescue the circuits.** Added after seeing the main result: starting all angles near zero gives 92.42 (5 seeds), the same
  as the standard start on those seeds.

With 5 seeds the smallest possible p-value is 0.06, so the 5-seed comparisons are descriptive.

## Limits

- **Our QMC-Net is 1.6 points below the paper's 93.80%**, and our best seed reached 92.9%. The paper does not state the input scaling, dropout,
  initial angles or embedding axis, and the authors' code was not available to us. Some choice of theirs may suit the circuits better. It would have to add at least
  0.6 points to the circuits and nothing to the classical block to close the gap.
- The residual result also shows that our training setup differs from theirs somewhere: the paper's curves show no overfitting.
- Input scaling matters a lot (4 to 7 points for the quantum model after 10 epochs). It was picked on validation data of a separate seed; the scaling used was the
  best of three for the quantum model as well as for the classical blocks.
- No model was tuned. All use the paper's learning rate, batch size and number of epochs.
- Circuits are simulated exactly, without shot or hardware noise, which would only lower the circuit results.
- Seeds share the same 27,000 images, resampled into different splits, so they are not fully independent.
- SAT-6, the paper's second dataset, was not tested.

## Reproducing

Download the 13-band EuroSAT images (`EuroSATallBands.zip`, for example from the `torchgeo/eurosat` dataset on Hugging Face), then run
`python data.py <folder>`, `python run_all.py` and `python analyse.py`. Needs `g++`, `tifffile` and `scikit-image`. `test_circuits.py` checks every circuit
and its gradient against PennyLane. All tables are in [results/summary.md](results/summary.md).
