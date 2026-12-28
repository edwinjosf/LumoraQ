# Low-label quantum heads, 13 bands and the paper's recipe: test plan

Written before any 13-band model was scored on the test split. It follows the full text of Bui and Vo (ECIS 2026,
doi 10.1109/ECIS69634.2026.11604456); the first study (PREREGISTRATION.md) had only the abstract.

## Claim

Test accuracy, mean of three seeds: at 5% labels 87.2 (two-layer head), 89.1 (matched head), 90.0 (4 qubits), 91.5 (8 qubits);
at 10% labels 92.1, 93.2, 93.8, 94.4. So the 8-qubit head leads the larger classical head by 4.3 and 2.3 points, and the
matched head by 2.4 and 1.2. The text mentions standard deviations but none are printed.

## What follows the paper

13 bands, per-band standardization from the training split, 70/15/15 stratified split, flips and small rotations; pretrained
ResNet50 frozen up to the third residual stage, last stage and head trained; Adam, learning rate 1e-4, weight decay 1e-4,
batch 64, at most 50 epochs, learning rate reduced on plateau, early stopping, best-validation checkpoint; the same settings
for every head; validation and test splits kept whole at every label fraction.

## What the paper leaves out, and our choice

Circuit depth, gates and entangling pattern, angle scaling, hidden width and activation, adaptation of the first layer to 13
bands, plateau and early-stopping patience, rotation range, simulator details. Fixed by us: see `ms_run.py` and `ms_model.py`.
Circuit and head choices were piloted on validation images (draws 900-901, 5% labels, `results/ms_pilot/pilot.md`): 17 settings
for the 8-qubit head and 9 for the classical heads. This is a close re-creation, not an exact replication.

The pilot showed that at the stated learning rate our circuit heads mostly fail to fit even the training images, while every
simple classical head trains normally. Two arms are therefore tested:

- **Stated recipe** (1e-4 for all weights): 8-qubit head with the best validation accuracy under that recipe
  (`q8-ry-1-bn`), against `full512` and `relu8`.
- **Recipe that suits the circuit**: the best 8-qubit setting found (`q8-strong-2-bn@100`: BatchNorm before the angles, head
  trained at 100 times the backbone's rate), against `full512` and the best matched head (`relu8@10`).

## Primary tests: 5% labels, draws 0-9

8-qubit minus two-layer head and 8-qubit minus matched head, in each arm: four paired two-sided Wilcoxon signed-rank tests,
Holm-corrected at 0.05, with 95% bootstrap intervals.

- **Supported** in an arm if the 8-qubit head is significantly ahead of both classical heads.
- Otherwise **not supported**. The reported gain (4.3 and 2.4 points) is **excluded** for this setup where the interval lies below it.

## Secondary, descriptive

- 10% labels (draws 0-4), 20% and 30% (draws 0-2).
- At 5%: no entanglement, no middle block, and 4 qubits.
- Generalization gap as defined in the paper: running training accuracy at the best-validation epoch minus test accuracy.
- How often three draws out of ten would show a lead by chance.
