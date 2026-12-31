# Does the EuroSAT gain of MLTQNN come from its quantum circuit?

**The gain is real, but it doesn't need the circuit.** With tuned settings we get the paper's numbers almost exactly, and the circuit also beats a classical block of the same size: by 1.7 points with 3,000 training images and by
6.8 with 300. But a fixed cosine and sine in its place, with no trained weights at all, scores the same.

## The claim

Fan et al. ([arXiv 2601.22195](https://arxiv.org/abs/2601.22195), January 2026) classify five EuroSAT classes with a small network and a 12-qubit circuit. They compare it with the same network with two classical
convolutions instead of the circuit, over three runs. The first of these convolutions has only two kernels, so the whole picture passes through two channels. We added the comparisons that the paper leaves out. The plan
was committed before any tuning ([PREREGISTRATION.md](PREREGISTRATION.md)).

The network is the same as theirs: with their three saved EuroSAT networks loaded, our code scores 96.0, 95.5 and 90.0%, against 95.6, 95.1 and 88.2% in their logs. The images are
our own draw, because theirs is not published.

## Main result, 20 seeds

| Pre-registered test | Training images | Difference in points (95% CI) | Seeds ahead | Holm-corrected p |
|---|---|---|---|---|
| Circuit minus their classical network | 3,000 | +3.42 (+2.75, +4.15) | 20 of 20 | 0.0002 |
| | 300 | +12.43 (+10.78, +14.29) | 20 of 20 | < 0.0001 |
| Circuit minus the same-size block without the narrow layer | 3,000 | +1.69 (+1.28, +2.18) | 20 of 20 | 0.0002 |
| | 300 | +6.76 (+5.59, +7.94) | 20 of 20 | < 0.0001 |

Under the rules of the plan:

- **"The published gain replicates" is supported** at both training sizes. The paper reports 3.7 and 12.1 points.
- **"The gain survives a fair comparison" is supported** at both sizes. It is the first of the five published claims we tested for which this holds, so our paper has to say so.

## Where the gain comes from

These comparisons were planned as secondary ones, without correction for their number.

![Test accuracy of every version](results/accuracy.png)

*Each dot is one of 20 seeds, each bar their mean. The two panels have different scales.*

| In the circuit's place | Trained weights there | 3,000 images | Circuit ahead by (95% CI) | 300 images | Circuit ahead by (95% CI) |
|---|---|---|---|---|---|
| **Their circuit** | 198 | **95.09** | | **87.86** | |
| Circuit without its trained entangling gates | 54 | 95.23 | -0.15 (-0.60, +0.29) | 89.03 | -1.17 (-2.10, -0.18) |
| Circuit with random, fixed angles | 0 | 94.79 | +0.29 (-0.18, +0.80) | 86.93 | +0.93 (+0.17, +1.78) |
| **Fixed cosine and sine, then averages** | 0 | **95.01** | +0.08 (-0.36, +0.52) | **87.46** | +0.40 (-0.72, +1.48) |
| Nothing, only averages | 0 | 94.42 | +0.67 (+0.19, +1.16) | 85.19 | +2.67 (+0.73, +4.83) |
| Wider classical network | 925 | 94.24 | +0.85 (+0.47, +1.29) | 81.68 | +6.18 (+5.13, +7.28) |
| Same size, one kernel per channel | 205 | 93.40 | +1.69 (+1.28, +2.18) | 81.10 | +6.76 (+5.59, +7.94) |
| Same size, rows and columns | 192 | 94.78 | +0.31 (-0.23, +0.88) | 79.35 | +8.51 (+6.07, +11.43) |
| Their classical network | 218 | 91.67 | +3.42 (+2.75, +4.15) | 75.43 | +12.43 (+10.78, +14.29) |

- **A cosine does the same job.** It has no trained weights, and the whole network has 158 fewer than the one with the circuit. With 3,000 images the two are within about half a point. With 300 the
  circuit could still be up to 1.5 points better, or 0.7 worse.
- **The trained entangling gates don't help.** Without them the circuit is level with 3,000 images and better by 1.2 points with 300. What entanglement is left comes from loading the picture.
- **Training the circuit adds little.** With random, fixed angles it loses 0.3 and 0.9 points.
- **The trained classical blocks are the weak point.** With 300 images, all four score below the version with nothing there. So beating a classical block of the same size says little here: that block does harm.

## The learning rates

**Lower than planned.** All four trained classical blocks chose 0.003, the lowest rate in the plan. After seeing the results we therefore also tried 0.001, on validation images only, with three seeds. It doesn't close the gap. The
same-size block changes by -0.4 points with 3,000 images and +0.3 with 300, and the circuit by -0.9 and -0.8. The largest rise is 0.7 points (rows and columns, 300 images), where the circuit is ahead by 8.5. The wider network
gains 0.4 points with 3,000 images, about half of its gap. The main runs were left as they were.

**The paper's own settings** (learning rate 0.01, second task weighted 5) give a larger gap, 4.2 and 18.4 points. They suit the circuit better than their classical network, which then reaches only 69.1 ± 5.7% with 300 images. The
paper reports 74.9%, which is close to our tuned value (75.4%). We don't know why.

## What this means

Of the five published claims we re-tested, this is the only one where the circuit beats a fairly trained classical block of the same size. But the comparison behind it can't show that the gain is quantum, because
the classical network it uses is worse than no block at all. The same was seen in our QMC-Net re-test (`experiments/qmcnet`), where a weight-free cosine recovered almost all of the gain. A classical block of the same
size is therefore not enough as a control. A fixed nonlinearity and an empty place belong next to it.

## Limits

- **One of their four datasets.** SAT-6, LCZ42 and PatternNet were not tested, nor their tests with unbalanced classes.
- **Our own code and our own draw of images.** Their code has no licence and their 5,000 images are not published.
- **Two classical blocks of the same size.** Another design could do better. The cosine shows that a classical function is enough, not that every classical block is.
- **The cosine comparison was secondary.** It was planned, but not one of the four main tests.
- All seeds share the same 3,500 test images. Circuits are computed exactly, without shots or hardware noise, as in the paper.
- After the plan was committed, the code was made four times faster and tuning was started again. Five finished validation runs were dropped. The network is the same: `test_mltqnn.py` compares it with PyTorch's own layers.

## Reproducing

```bash
python run.py tune      # 4 hours on 6 cores of an Apple M4
python run.py final     # 4 hours
python run.py lower     # 40 minutes, the learning rate check
python analyse.py
pytest test_mltqnn.py   # compares the circuit with a gate-by-gate simulation of all 12 qubits
```

All tables: [results/summary.md](results/summary.md).
