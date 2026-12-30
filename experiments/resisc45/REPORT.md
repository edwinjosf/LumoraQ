# Do 16 qubits help when the task leaves room for it?

**More qubits help, but the circuit does not.** On the 45 classes of RESISC45, 16 qubits score 74.37% and 8 qubits 67.60%. A classical block of the same size scores
74.41% with 16 units, and the same network with no circuit at all scores 74.26%. The gain comes from passing 16 numbers to the classifier instead of 8.

## The question

On EuroSAT, 16 qubits did no better than 8, and no circuit beat the network without one ([first study](../qubits16/REPORT.md)). Its main limit was that the task may have been too
easy: 8 numbers already did as well as all 256 features. This study repeats it on a harder dataset, with the same models, training and tests.

**The task has room.** Before any circuit was run, we checked that a linear layer on all 256 features beats the best classical 8-wide head by at least 2 points on validation
images. It does, by 10.7 ([results/headroom.md](results/headroom.md)). On EuroSAT the same gap was 0.07. The plan was then committed before any circuit saw this dataset and before any
test image was used ([PREREGISTRATION.md](PREREGISTRATION.md)).

## Main result: 45 classes, 10 seeds

| Between the features and the classifier | Weights in the block (4 / 8 / 16) | 4 wide | 8 wide | 16 wide |
|---|---|---|---|---|
| **Circuit, CZ ring** | 8 / 16 / 32 | 50.87 ± 0.61 | 67.60 ± 0.34 | **74.37 ± 0.39** |
| Circuit, CNOT ring | 8 / 16 / 32 | 44.15 ± 2.79 | 53.76 ± 4.95 | 65.19 ± 0.65 |
| Circuit without entanglement | 8 / 16 / 32 | 50.98 ± 0.54 | 67.28 ± 0.53 | 74.34 ± 0.24 |
| Classical block, same size | 8 / 16 / 32 | 50.78 ± 0.74 | 67.26 ± 0.48 | 74.41 ± 0.46 |
| Classical dense layer | 20 / 72 / 272 | 50.55 ± 0.65 | 66.81 ± 0.54 | 73.97 ± 0.43 |
| Nothing | 0 | 51.29 ± 0.67 | 67.67 ± 0.34 | 74.26 ± 0.33 |

*Test accuracy (%), mean ± standard deviation over seeds. A single linear layer on all 256 features scores 76.87 ± 0.19.*

![Test accuracy against the number of qubits](results/accuracy_vs_qubits.png)

| Pre-registered test, CZ ring | Difference in points (95% CI) | Seeds ahead | Holm-corrected p |
|---|---|---|---|
| 16 qubits minus 8 qubits | +6.77 (+6.49, +7.04) | 10 of 10 | 0.006 |
| 16 qubits minus classical block of the same size | -0.03 (-0.37, +0.35) | 3 of 10 | 0.95 |
| 16 qubits minus nothing | +0.11 (-0.22, +0.46) | 4 of 10 | 0.95 |

Under the pre-registered rules, "more qubits help" is **supported** and "the circuit helps" is **not supported**. The intervals leave room for a circuit effect of at most about
half a point.

## Secondary results

- **The gain from 8 to 16 is not quantum.** It is 6.77 points with the CZ circuit and 6.60 with nothing in its place. The difference between the two gains is +0.17 (95% CI -0.29 to +0.63).
- **Entanglement makes no difference to the CZ circuit.** At 16 qubits, with minus without is +0.03 points (-0.20 to +0.29).
- **The CNOT circuit is far behind.** At 16 qubits it trails the CZ circuit by 9.18 points in 10 of 10 seeds, and it is behind the network without a circuit at every size.
- **All 256 features do better than 16 numbers.** The linear layer without any narrow middle is 2.49 points ahead of the 16-qubit model in 10 of 10 seeds.
- **One side comparison slightly favours the circuit.** At 8 wide, the CZ circuit is 0.35 points ahead of the same-size classical block (uncorrected p = 0.03). It is not one of the
  primary tests, it does not appear at 4 or 16 wide, and at 8 the circuit is level with nothing at all (-0.06).

## Together with the EuroSAT study

| | EuroSAT, 10 classes | RESISC45, 45 classes |
|---|---|---|
| Room above 8 numbers, classical heads on validation images | 0.07 | 10.70 |
| 16 qubits minus 8 qubits | +0.07 | +6.77 |
| Nothing, 16 wide minus 8 wide | +0.06 | +6.60 |
| 16 qubits minus classical block of the same size | +0.03 | -0.03 |
| 16 qubits minus nothing | +0.03 | +0.11 |

Comparing only 8 with 16 qubits on RESISC45 would look like strong evidence for bigger circuits. The network without a circuit shows that it is not.

## Limits

- **The best learning rate was the highest one offered (0.3) for almost every narrow head.** From 0.1 to 0.3, validation accuracy at 16 wide rose by 0.3 points for the CZ circuit and the
  same-size block and 0.1 for nothing, so a higher rate is unlikely to separate them. The CNOT circuit rose by 4.4, so its scores above are probably too low.
- Images were reduced from 256 to 64 pixels to fit the same backbone, which scores 80.0% on validation images. Larger networks do much better on this dataset.
- Two layers only. Deeper circuits, other encodings and data re-uploading were not tested.
- One backbone and one split. Seeds vary the heads' starting weights and batch order, so the intervals do not cover other splits or backbones.
- The circuits had 30 settings to tune over and the classical blocks 15, which favours the circuits.
- Circuits are computed exactly, without shot or hardware noise. With two layers, the CZ circuit equals a short formula in cosines, so a lead here would not have been a
  computational advantage.

## Reproducing

```bash
python data.py <folder>   # NWPU-RESISC45.zip and the three split lists, from huggingface.co/datasets/torchgeo/resisc45
python features.py        # backbone and features, about 8 minutes on an Apple M4
python headroom.py        # the check, 1 minute
python run.py tune        # 37 minutes on 7 cores
python run.py features    # test features
python run.py final       # 4 minutes
python analyse.py
```

RESISC45: Cheng, Han and Lu, "Remote Sensing Image Scene Classification: Benchmark and State of the Art", Proc. IEEE 105 (2017), doi 10.1109/JPROC.2017.2675998. The copy used is licensed CC BY-NC 4.0.
