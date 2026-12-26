# Headline models, before and after the evaluation fixes

| Model | June 2026 | Corrected test accuracy | Runs |
|---|---|---|---|
| BaselineCNN | 84.10% (validation) | 83.95% | 1 |
| StrongCNN | 93.26% | 90.44% | 1 |
| Hybrid, 4-qubit VQC | 63.04% | 62.19 ± 2.80% | 5 seeds, mean ± s.d. |
| Hybrid, 8-qubit VQC | 78.35% | 70.56 ± 6.38% | 5 seeds, mean ± s.d. |

The settings are those of the notebooks: 15 epochs, batch size 32, Adam, best validation epoch.

The hybrid results depend strongly on the random seed: the 8-qubit model ranges from 62.3% to 77.3%
over five seeds.
The June figures of 64.10% and 78.35%, two runs of the same 8-qubit design, lie inside or just above
that range, so a single run says little. The 8-qubit model beats the 4-qubit one by 8.4 points on average, not the 15 points reported in June.
The two CNN rows are single runs. Better training settings raise the accuracies a lot: with tuned training and a
stronger backbone, an 8-qubit head reaches 94.6% and a classical 8-unit head 95.6% (`experiments/4class`).

## What was wrong

`audit_june.py` replays the June notebooks' random calls and gets their splits back. The class counts
in the saved reports confirm the match for three of the four results.

| Fault | Evidence | Fix |
|---|---|---|
| Each notebook drew its own split | 71% of StrongCNN's test images were in its training set, and about 70% for the hybrids' backbone. StrongCNN scores 93.26% on that test set and 92.79% on the images in it that it had not trained on | One stratified split with its own seed |
| Validation and test images were augmented | StrongCNN's validation accuracy is 90.4% with augmentation and 92.1% without | Augmentation on training images only |
| The frozen backbone's BatchNorm statistics kept updating | The statistics in both released hybrid checkpoints differ from the backbone they started from | Frozen blocks stay in evaluation mode |
| Notebook 04 built an 8-qubit model | The file released as the 4-qubit model holds an 8-qubit one | `HybridModel(n_qubits=4)` |

The split behind the 78.35% result could not be recovered, and its checkpoint was not released. The
released 8-qubit checkpoint scores about 64%.

## Reproducing

```bash
python experiments/headline/rerun.py baseline
python experiments/headline/rerun.py strong
python experiments/headline/rerun.py heads      # after strong
python experiments/headline/audit_june.py <folder with the .pth files of both GitHub releases>
```
