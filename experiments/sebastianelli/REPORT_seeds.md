# Sebastianelli et al.: does the result hold over 10 seeds?

**Yes. The circuit still adds nothing.** Over 10 seeds, the 4-qubit circuit and a dense layer in its place are level: 84.92 against 85.32% on RGB,
and 94.71 against 94.95% on 13 bands. The reported gain of about 9 points is ruled out in this setup.

The plan was committed before the new runs were started ([PREREGISTRATION_seeds.md](PREREGISTRATION_seeds.md)).

## Main result

| Images | Circuit | Dense layer | Circuit minus dense layer (95% CI) | Seeds where the circuit leads | Holm-corrected p | Verdict |
|---|---|---|---|---|---|---|
| RGB | 84.92 ± 1.20 | 85.32 ± 0.78 | -0.40 (-1.26, +0.42) | 3 of 10 | 0.58 | Not supported |
| 13 bands | 94.71 ± 0.39 | 94.95 ± 0.34 | -0.23 (-0.59, +0.13) | 4 of 10 | 0.57 | Not supported |

*Test accuracy (%), mean ± standard deviation over seeds 0 to 9. The paper reports 92% with the circuit and 82 to 83% for its classical models.*

A lead of more than about 0.4 points on RGB, or 0.1 on 13 bands, lies outside the intervals. The dense layer isn't shown to be better either.

## What changed from three seeds

- **The small RGB lead was chance.** Seeds 0 to 2 had the circuit 0.58 points ahead. The seven new seeds have it 0.82 behind, and it leads in one of them.
- **Three seeds could have pointed either way.** Over the 120 ways to pick three of these ten seeds, the RGB difference runs from -1.86 to +1.31
  points, and the circuit is ahead in 27% of them. On 13 bands it runs from -0.89 to +0.48, with the circuit ahead in 23%.
- **The new seeds alone agree** with the main result: -0.82 (-1.77, +0.11) on RGB and -0.26 (-0.74, +0.25) on 13 bands.

## Check runs

Seed 0 of the circuit was repeated on the computer used for the new seeds. It is not part of the analysis above.

| Images | Original | Repeated |
|---|---|---|
| RGB | 84.05 | 86.02 |
| 13 bands | 95.19 | 95.65 |

The first training passes agree closely, then the runs drift apart, as small rounding differences between processors add up. The same seed on another
processor is therefore close to a new random run, and a single RGB run can move by about 2 points.

## Limits

- Seeds 0 to 2 ran on a different computer from seeds 3 to 9. Both models of a pair always ran on the same one.
- Seeds 0 to 2 were known when the plan was written, which is why the new seeds are also shown alone.
- The other four models of the study still have 3 seeds.
- Seeds vary the starting weights and the batch order. The split is fixed, so the intervals do not cover other splits.
- The re-creation differs from the authors' code in the ways listed at the top of `recreate.py`, such as exact simulation instead of 800 shots.

## Reproducing

```bash
python build_ms_cache.py <EuroSAT_MS folder>     # 13-band images, once
python share_ms_cache.py                         # lets parallel runs share one copy
SEEDS="3 4 5 6 7 8 9" MODELS="q_realamp c_match" bash run_all.sh 6 1     # about 4 hours on an Apple M4
python analyse_seeds.py                          # results/seeds_summary.md
```
