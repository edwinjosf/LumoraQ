# Experiments

Except where noted, the studies use the same stratified 70/15/15 split (seed 1234, the one in `src/dataset.py`), augment
training images only (where augmentation is used), choose settings on validation images and use the
test images once per run. Part of the Sebastianelli study uses the 13-band images instead of RGB.

| Folder | Question | Report | Paper section |
|---|---|---|---|
| [headline/](headline/) | What do the four models in the main README score with the corrected pipeline? | [README](headline/README.md) | not used |
| [4class/](4class/) | Do an 8-qubit VQC head and QSVM beat matched classical models? Includes the targeted tests and the pre-registered raw-pixel study | [REPORT_4class.md](4class/REPORT_4class.md), [pre-registration](4class/PREREGISTRATION_step8.md) | 6 |
| [sebastianelli/](sebastianelli/) | Does the 9-point gain of Sebastianelli et al. (2022) replicate, on RGB and 13 bands? | [summary.md](sebastianelli/results/summary.md) | 3 |
| [qmcnet/](qmcnet/) | Do the quantum circuits of QMC-Net (2026) add accuracy beyond a classical block of the same size? Uses a new 70/15/15 split per seed | [REPORT.md](qmcnet/REPORT.md), [pre-registration](qmcnet/PREREGISTRATION.md) | 4 |
| [lowlabel/](lowlabel/) | Does an 8-qubit head win with 5% of the labels, as Bui and Vo (2026) report? | [REPORT.md](lowlabel/REPORT.md), [pre-registration](lowlabel/PREREGISTRATION.md) | 5 |
| [qucnet/](qucnet/) | Do the 16 quantum circuits of QuCNet (CVPR 2026) add accuracy? Uses its own 80/20 split per seed, as that paper does | [REPORT.md](qucnet/REPORT.md), [pre-registration](qucnet/PREREGISTRATION.md) | not used |
| [qubits16/](qubits16/) | Does accuracy keep rising from 4 to 8 to 16 qubits, and is it the circuit? | [REPORT.md](qubits16/REPORT.md), [pre-registration](qubits16/PREREGISTRATION.md) | not used |

## Rebuilding the tables

The per-run results are in the repository, so the tables and figures can be rebuilt without training:

```bash
(cd experiments/4class && for s in make_report make_qsvm_report make_extra_report make_rawpixels_report make_confirm_report; do python $s.py; done)
(cd experiments/sebastianelli && python make_report.py)
(cd experiments/lowlabel && python analyse.py)
(cd experiments/qmcnet && python analyse.py)
(cd experiments/qucnet && python analyse.py)
(cd experiments/qubits16 && python analyse.py)
python paper/make_numbers.py        # paper/numbers.tex
```

To train again, use the `run_*.sh` script in each folder. The images are read from `data/eurosat/2750`,
where `torchvision` puts them. Set `EUROSAT_DIR` to use another folder.
