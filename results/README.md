# June 2026 results

The files here are the original June 2026 outputs, kept as a record. They were measured partly on
images the models had been trained on, so do not quote them. The corrected results are in
[experiments/headline/results](../experiments/headline/results/).

| File | What it is |
|---|---|
| `strong_cnn_results.json` | StrongCNN, 93.26% |
| `vqc_4q_fulldataset_results.json` | first 4-qubit trial, 51.92%, tested on 1,200 images only |
| `vqc_4q_fulldataset_results_v2.json` | 4-qubit hybrid, pretrained backbone, 63.04% |
| `vqc_8q_fulldataset_results.json` | 8-qubit hybrid, 64.10%; the released 8-qubit checkpoint scores the same on this split (64.07%) |
| `vqc_8q_fulldataset_results_v2.json` | 8-qubit hybrid, pretrained backbone, 78.35%; its checkpoint was not released |

The 59% (4-qubit) and 76% (8-qubit) results in `RESEARCH_SUMMARY.md` came from the first full runs.
Their files were later replaced and remain in the git history (commits `7e7b88a` and `755b68c`).

New runs of the notebooks write files named `*_split1234_*`, so they do not overwrite these.
