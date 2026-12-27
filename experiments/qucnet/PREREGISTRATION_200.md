# QuCNet at the paper's 200 epochs: test plan

Written before any of the new runs was started. It extends [PREREGISTRATION.md](PREREGISTRATION.md), and everything not mentioned here stays the same.

## Why

The main comparison used 50 epochs, and only two seeds were run at the paper's 200. This adds enough seeds at 200 to settle whether the paper's
gain of 0.78 points from the circuits is there.

## Already known

- 200 epochs, seeds 0 and 1: with circuits 97.19 and 97.19, without 97.31 and 97.15. Differences -0.13 and +0.04 points.
- 50 epochs, seeds 0 to 9: circuits minus none is -0.22 points on average, with a standard deviation of 0.24 between seeds. The new seeds use the same
  splits and initial weights as seeds 2 to 9 there, so their 50-epoch results are known.

## New runs

`qucnet` and `tile` (the network without circuits), 200 epochs, seeds 2 to 9: 16 runs with the unchanged `train.py`. The number is fixed. Accuracies are not looked at
until all 16 are done, and there are no further seeds after that. An interrupted run resumes from its last checkpoint.

## Test

Test accuracy at the last epoch, circuits minus none, paired by seed, **on the eight new seeds only**. Mean with a 95% Student t interval.

1. **The paper's gain is ruled out in this re-creation** if the interval lies entirely below +0.78.
2. **The circuits help** if the interval lies entirely above 0. They **hurt** if it lies entirely below 0. Otherwise no difference is shown.

If the spread is like that at 50 epochs, the interval is about 0.2 points wide on each side, so a real gain of 0.78 could not be missed and one of 0.3 would usually be found.

A two-sided Wilcoxon signed-rank test is reported next to it. All ten seeds together, with seeds 0 and 1 marked as known beforehand, are descriptive. So are the
comparison with 50 epochs and the best epoch picked on the test images.
