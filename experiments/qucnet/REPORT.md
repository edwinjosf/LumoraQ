# Do QuCNet's quantum circuits help on EuroSAT?

**Not in our re-creation.** At the paper's 200 epochs, QuCNet scores 97.29% and the same network with the circuits removed 97.30%, over 10 seeds.
The paper reports the circuits 0.78 points ahead. Eight seeds run to a plan fixed in advance rule out a gain that large on average (95% interval -0.30 to +0.31).
At 50 epochs, the circuits also tie with a classical block of the same size.

## The claim

Komal et al. ([CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Komal_QuCNet_Quantum_Deep_Learning_Driven_Multi-Circuit_Network_for_Remote_Sensing_CVPR_2026_paper.html))
turn each image into 64 numbers with a small convolutional network. Sixteen 4-qubit circuits, sharing 64 trainable angles, turn those into 256
probabilities for a linear classifier. They report 97.56% on EuroSAT, against 96.78% without the circuits. We found no seeds or spread for these
two numbers, and no comparison with a classical block of the circuits' size.

This is a re-creation. The authors' [repository](https://github.com/cvpr-quantum/QuCNet-CVPR26) has no code yet, and the PDF of the main paper could not be
downloaded. The model and recipe come from the supplement, the authors' [poster](https://cvpr.thecvf.com/virtual/2026/poster/38219) and a
[third-party summary](https://en.papernotes.org/CVPR2026/remote_sensing/qucnet_quantum_deep_learning_driven_multi-circuit_network_for_remote_sensing_ima/), which is our
source for the two EuroSAT numbers. The rebuilt models have exactly the weight counts on the poster: 78,106 with circuits and 78,042 without. The plan was
pushed before any test image was scored ([PREREGISTRATION.md](PREREGISTRATION.md)). A second plan for the 200-epoch runs was pushed before they started
([PREREGISTRATION_200.md](PREREGISTRATION_200.md)).

## At the paper's 200 epochs

| Model | Seeds | Test accuracy (%) | Paper (%) |
|---|---|---|---|
| QuCNet circuits | 10 | 97.29 ± 0.22 | 97.56 |
| Circuits removed, features repeated | 10 | 97.30 ± 0.24 | 96.78 |

| Circuits minus none | Seeds | Difference in points (95% t interval) | Seeds ahead | Wilcoxon p |
|---|---|---|---|---|
| **Pre-registered test: new seeds, 2 to 9** | 8 | +0.00 (-0.30, +0.31) | 4 of 8 | 0.64 |
| All seeds, including 0 and 1, which were known before the plan | 10 | -0.01 (-0.24, +0.23) | 5 of 10 | 0.56 |

By the rules of the plan, an average gain of 0.78 points is ruled out in this re-creation, and no difference between the two models is shown. A smaller gain or loss, up to about 0.3 points, is still possible.

**One seed alone would have reproduced the paper.** With seed 5 the circuits score 97.69 and the network without them 96.89, a gain of 0.80 points. The other nine
seeds range from -0.30 to +0.19. The spread between seeds (standard deviation 0.37) was larger than the 0.24 expected from the 50-epoch runs, mostly because of
this seed, so the interval is wider than planned. A single pair of runs cannot settle an effect of this size.

## 50 epochs: 10 seeds, with a classical block

| Between the 64 features and the classifier | Weights in the model | Test accuracy (%) | Paper (%) |
|---|---|---|---|
| QuCNet circuits | 78,106 | 96.91 ± 0.26 | 97.56 |
| Classical block of the same size | 78,106 | 96.87 ± 0.22 | not found |
| The same circuits without entangling gates | 78,106 | 97.15 ± 0.18 | not found |
| Nothing, features repeated to fill 256 inputs | 78,042 | 97.13 ± 0.21 | 96.78 |
| Nothing, plain 64 features | 76,122 | 97.11 ± 0.25 | not found |

*Mean ± standard deviation over seeds.*

![Test accuracy by model](results/block_comparison.png)

| Pre-registered test | Difference in points (95% CI) | Seeds ahead | Holm-corrected p |
|---|---|---|---|
| Circuits minus nothing | -0.22 (-0.37, -0.09) | 2 of 10 | 0.039 |
| Circuits minus classical block | +0.04 (-0.11, +0.19) | 6 of 10 | 0.57 |

The first plan called the claim supported only if both differences were significantly positive. Neither is, so it is **not supported**. The small deficit against
the network without circuits is specific to the short training: it is gone at 200 epochs.

## Secondary results (50 epochs unless stated)

- **Entanglement does not help.** Removing the entangling gates raises accuracy by 0.24 points (95% CI 0.08 to 0.42). What is left is
  single-qubit rotations, which a classical computer evaluates trivially.
- **The simplest model does as well as any.** Feeding the 64 features straight to a linear layer gives 97.11 with 1,984 fewer weights.
- **Picking the best epoch on the test images** would add about 0.1 points to every model, at 50 and at 200 epochs. That does not explain the paper's gap.

## Limits

- **Our QuCNet is 0.27 points below the paper's 97.56** at 200 epochs, about one standard deviation between seeds. Our version without circuits is 0.52 above the paper's 96.78.
  So our version without circuits, or its training, may differ from theirs.
- The classical block, the circuits without entanglement and the plain linear layer were run at 50 epochs only.
- Not stated in our sources, and chosen here: batch size, image size, augmentation, initial angles, which epoch is scored, and how the network without
  circuits fills the classifier's 256 inputs. The main PDF may state some of them.
- The classical block is the best of three designs in one trial run each. Other classical blocks may do better or worse. It is not needed for the conclusion,
  because the network with nothing in that place already does as well as the circuits.
- In the single trial run used for these choices, the circuits were ahead of the same-size classical blocks (96.52 against 95.96 for the best) and of the network with repeated
  features (96.33). Ten seeds did not confirm it.
- No model was tuned. Circuits are simulated exactly, without shot or hardware noise.
- Seeds share the same 27,000 images, resampled into different splits, so they are not fully independent.
- Only EuroSAT was tested. The paper reports larger gains on some of its other datasets, up to 3.5 points, and these remain untested.

## Reproducing

`python data.py <EuroSAT RGB zip or folder>`, `python run_all.py final`, `python run_all.py long`, `python analyse.py`. Needs `g++` and a CPU with
AVX-512 bfloat16. `test_models.py` checks the weight counts, the circuit against a gate-by-gate simulation and the fast batch norm against PyTorch.
All tables are in [results/summary.md](results/summary.md).
