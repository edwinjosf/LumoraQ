# Sebastianelli et al. with 10 seeds: test plan

Written before any of the new runs was started. Seeds 0 to 2 had already been run and scored.

## Question

Sebastianelli et al. (2022) report 92% on EuroSAT with a 4-qubit circuit against 82 to 83% for classical models, a gain of about 9 points.
In our re-creation from their code, the circuit and a dense layer in its place were level, but over 3 seeds only. Does that hold over 10?

## Runs

- `q_realamp` (their best circuit) and `c_match` (the same network with the circuit replaced by a dense layer), on RGB and on 13 bands.
- Seeds 3 to 9, 50 epochs: 28 new runs. Together with the existing runs this gives seeds 0 to 9.
- Models, training, split and choice of epoch are those of `recreate.py`, unchanged. The test images are scored once per run.
- The new runs use a different computer (Apple M4) from seeds 0 to 2. Both models of a pair always run on the same one.

## Primary tests

Test accuracy of `q_realamp` minus `c_match`, paired by seed over seeds 0 to 9: one two-sided Wilcoxon signed-rank test for RGB and one for 13 bands,
Holm-corrected over the two at 0.05, with 95% bootstrap intervals (`analyse_seeds.py`).

- **Supported** on a band set if the circuit is significantly ahead there. Otherwise **not supported**.
- The reported gain of about 9 points is **excluded** for this setup where the interval lies below 9.

## Secondary, descriptive

- Seeds 3 to 9 on their own, because seeds 0 to 2 were known when this was written.
- What three of the ten seeds could have shown.

## Check runs, not part of the analysis

`q_realamp` with seed 0 is repeated on the new computer, on RGB and on 13 bands, to confirm that the rebuilt 13-band images and the setup agree with
the existing results. Exact equality is not expected across processors.

## Known before writing this

| Images | Circuit minus dense layer, seeds 0 to 2 | Mean |
|---|---|---|
| RGB | -0.77, +1.19, +1.33 | +0.58 |
| 13 bands | +0.17, -0.22, -0.47 | -0.17 |

A gain of 9 points is already very unlikely. The new seeds are meant to measure the remaining difference more precisely.
