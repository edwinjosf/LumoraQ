# Do 8-qubit heads help on EuroSAT when labels are scarce?

> **Update, 28 December 2026.** The full paper is now available, and the study was repeated with its 13-band data and training recipe:
> see [REPORT_MS.md](REPORT_MS.md). This page is the earlier study, made from the abstract only. The 4.3 points turned out to be
> against a two-layer classical head, which was not tested here.

**No, not in our re-creation.** With 5% of the labels, an 8-qubit head on a frozen ImageNet ResNet50 scored 2.1 to 2.2
points *below* a classical head of the same size and 4.0 to 5.4 points below a plain linear head. It was behind both in all
20 label draws, at both input sizes. The reported gain of up to 4.3 points did not appear at any label fraction,
and with the whole backbone fine-tuned the 8-qubit head still trailed, by 0.6 and 1.1 points.

## What was tested

Bui and Vo (ECIS 2026, doi 10.1109/ECIS69634.2026.11604456) put a standard linear head, a parameter-matched classical head,
and 4- and 8-qubit circuit heads on a pretrained ResNet50. They report that the 8-qubit head gains up to 2.3 points at 10% of
the labels and 4.3 points at 5%, over three seeds, and suggest that the circuit acts as an implicit regularizer. They do not
claim a computational advantage.

**This is a re-creation, not a re-run.** Only the abstract could be read. It does not say which bands were used, the input
size, whether the backbone was frozen, the circuit, the optimiser, the split, or which baseline the 4.3 points refer to. We
used RGB and varied the other choices where we could. The plan was fixed and pushed before any test image was scored
([PREREGISTRATION.md](PREREGISTRATION.md)).

## Main result: 5% of the labels (947 images), 20 draws

| Input | Baseline | 8-qubit head | Baseline | Difference (95% CI) | Draws where the circuit leads |
|---|---|---|---|---|---|
| 64 px | Matched classical | 82.23 | 84.45 | -2.22 (-2.63, -1.80) | 0 of 20 |
| 64 px | Linear | 82.23 | 87.67 | -5.44 (-5.91, -4.94) | 0 of 20 |
| 224 px | Matched classical | 88.95 | 91.07 | -2.12 (-2.43, -1.81) | 0 of 20 |
| 224 px | Linear | 88.95 | 92.98 | -4.03 (-4.45, -3.63) | 0 of 20 |

All four differences are significant (Holm-corrected Wilcoxon p < 0.001). Under the pre-registered rule the claim is not
supported, and a 4.3-point gain is excluded in this setup.

![Accuracy against label fraction](results/accuracy_vs_labels.png)

*Mean of 20 draws; bars are one standard deviation. The two panels use different vertical scales.*

## Secondary results

- **More labels.** The 8-qubit head is also behind both baselines at 10, 20 and 30%. Its deficit tends to shrink as
  labels are added, the opposite of the reported trend.
- **Generalization gap.** At 5% the circuit's gap between labelled and test accuracy is larger than the matched head's
  (17.8 against 15.4 points at 64 px, 11.0 against 8.9 at 224 px). It fits the labelled images perfectly, so it shows no sign
  of regularizing.
- **Entanglement hurts.** Removing the CNOT gates raises the circuit head by 2.5 to 3.6 points. What remains is eight
  independent one-qubit rotations, which a classical computer evaluates trivially. That version slightly beats the matched
  tanh layer (by 0.4 to 1.1 points) but only ties a head with no middle block at all
  (within 0.5 points).
- **Other circuits.** Basic entangling layers and data re-uploading score lower than the main circuit.
- **Other ImageNet weights.** With a modern ResNet50 checkpoint the 8-qubit head trails by 2.6 (matched) and 5.0 (linear).
- **One untuned recipe for all heads.** The circuit falls much further behind (67.6 against 78.4 at 64 px). Tuning helps the
  circuit more than the classical heads, so our tuning did not cause the deficit.
- **Whole backbone fine-tuned** (64 px, 5% of the labels, 10 draws). Differences shrink but the order stays the same: linear
  93.36, matched classical 92.85, 8-qubit 92.30. The circuit trails the linear head by 1.06 points (95% CI 0.72 to 1.39,
  0 of 10 draws ahead) and the matched head by 0.55 (0.14 to 1.02, 3 of 10 ahead, borderline at p = 0.049). A gain near 4.3
  points is ruled out here too. The best backbone learning rate was the highest of the three tried, for every head.

## Could three seeds have shown the gain by chance?

Not for the 8-qubit head in our setup: none of the 1,140 ways to pick three of our 20 draws gives it a lead over either
baseline, under any frozen-backbone recipe. With the backbone fine-tuned, 6% of three-draw picks show a lead over the matched head, of
at most 0.15 points.

The 4-qubit pair is different. Heads with only 4 units vary by up to 8 points between draws, because some runs stop recognising a class
(at 224 px and 10% labels, 8 of the 20 matched 4-unit runs do).
Three draws then show the 4-qubit circuit at least 4.3 points ahead of its matched 4-unit head in 7 to 34% of cases,
depending on the setting. This check on the 4-qubit pair was added after seeing the results. At 10% labels and 224 px the
4-qubit circuit leads its matched head by 3.4 points on average, driven by unstable runs of the classical 4-unit head. It
still trails the linear head by 5.5 points there.

So a three-seed gain over a very narrow matched head can be noise. We cannot tell whether that happened in the paper.

## Limits

- The authors' code and full text would be needed to say that their result does not replicate. A different circuit, the
  multispectral bands or a different matched head could behave differently.
- Circuits are simulated exactly, without shot or hardware noise.
- Tuning used the full validation split, which is larger than a real low-label user would have. This applies to every head.
- The test images are shared by all draws, so intervals reflect variation in labels and training, not in test images.

## Reproducing

`extract_features.py he 64` (also `he 224`, `rsb 224`), then `run_tuning.sh`, `run_final.sh`, `run_finetune.sh` and
`analyse.py`. `test_heads.py` checks the circuits against PennyLane. All tables are in
[results/summary.md](results/summary.md).
