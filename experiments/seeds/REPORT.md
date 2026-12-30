# How often do three seeds show a gain that isn't there?

**A small false lead is common. A large one is rare, unless training is unstable.** Across 19 planned comparisons where the circuit has no real gain, three seeds put it ahead in 26% of
cases on average, but by 0.5 points or more in only 5%. Three seeds could reach the gain a paper reported in just one comparison.

So with three seeds, luck could explain one of the published gains we tested. In our setup it can't explain the others.

## What was compared

All 20 primary comparisons in our studies that set a quantum circuit against a classical model, or against the same network without the circuit, and have at least 10 seeds. For each, we took
every way to pick three of the seeds (120 for 10 seeds, 1,140 for 20) and looked at the average difference in test accuracy. No new training was done.

- **A lead** means the circuit is ahead on average over the three seeds.
- **A large lead** means by 0.5 points or more. That is below every published gain we tested. The smallest is 0.78.
- **A real gain** means the circuit is ahead over all seeds, with Wilcoxon p < 0.05. Only one of the 20 qualifies: QMC-Net against no circuit. A classical block of the same size
  gives that network at least the same gain, so it is real but not quantum.

## Result

![How often three seeds put the circuit ahead](results/false_gains.png)

*Each bar is the share of three-seed picks in which the circuit is ahead, with the share for 0.5 points or more in brackets. Right: the difference over all seeds, and in the pick of three that
favours the circuit most.*

- **When two models are level, three seeds say little about which is better.** In 13 of the 19 comparisons some pick shows the circuit ahead, in up to 67% of picks.
- **A large false lead is possible in 5 of the 19.** They are the comparisons in which the difference varies most between seeds, relative to how far behind the circuit is.
- **It has happened to us.** On Sebastianelli RGB, the first three seeds put the circuit 0.58 points ahead. Over ten seeds it is 0.40 behind. About 1 in 8
  picks of three from those ten seeds show a lead of 0.5 or more.

## Could luck explain the published gains?

| Claim, as re-created here | Reported gain | Reached with one seed | Reached with three seeds |
|---|---|---|---|
| Bui and Vo, authors' recipe, against the same-size head | 2.4 | 40% | **39%** |
| Bui and Vo, authors' recipe, against the two-layer head | 4.3 | 0% | 0% |
| Bui and Vo, better recipe, against either head | 2.4 and 4.3 | 0% | 0% |
| QuCNet, 200 epochs, against no circuit | 0.78 | 10% | 0% |
| Sebastianelli, RGB and 13 bands | about 9 | 0% | 0% |

- **Bui and Vo against the same-size head: yes, it could.** Their recipe trains small heads so unreliably that the difference varies by 25 points between label draws.
- **QuCNet: only if the paper reports a single run.** One of our ten seeds shows +0.80, almost exactly the published gain. We found no number of seeds for its EuroSAT result.
- **The rest: no.** Those gains are far larger than anything our seeds produce. The choice of classical model or training details are likelier reasons. In QMC-Net, for example, the gain
  over no circuit is real, and a classical block of the same size matches it.

## How many seeds are enough?

It depends on how much the difference varies between seeds. If its standard deviation is s, the 95% margin is about 2.5 s with three seeds and 0.7 s with ten. On Sebastianelli RGB
(s = 1.4) that is 3.5 points against 1.0.

| Seeds | Average share with a lead | Average share with a large lead | Comparisons where a large lead is possible |
|---|---|---|---|
| 1 | 28% | 11% | 8 of 19 |
| 3 | 26% | 5% | 5 of 19 |
| 5 | 27% | 4% | 4 of 19 |
| 3, not paired | 27% | 5% | 9 of 19 |

*"Not paired" sets any three circuit runs against any three classical runs, as when a paper does not match its seeds.*

## Limits

- **Descriptive.** This was planned after the studies' results were known. The 0.5-point threshold was fixed before these shares were computed.
- The picks come from our own 10 or 20 seeds, so they overlap and show what those seeds allow, not every possible outcome.
- Our re-creations differ from the original papers, whose runs may vary more or less than ours.
- The comparisons are not independent. Several share the same circuit runs, and eight of the 20 come from one claim (Bui and Vo).
- Only luck with seeds is measured. Trying many settings and reporting the best one is a separate way to get a false gain.

## Reproducing

```bash
python collect.py     # reads the saved results from the studies' commits -> results/differences.json
python analyse.py     # tables and figure
```

All numbers: [results/summary.md](results/summary.md).
