# Does accuracy keep rising from 8 to 16 qubits?

**No, not once training is tuned.** Over 10 seeds, the 16-qubit circuit scores 96.23% and the 8-qubit one 96.16%. The circuit adds nothing at any size:
the same network with no circuit at all scores 96.21% and 96.14%. The rise from 4 to 8 qubits is real, but it comes from passing more numbers to
the classifier, and the network without a circuit shows the same rise.

## The question

In June 2026 the hybrid with 8 qubits beat the one with 4, and 16 qubits was left as future work. More qubits also means a wider layer in front
of the circuit and more numbers after it, so this study runs each size with the circuit, with a classical block that has the same number of weights, and with
nothing in between. The plan was committed before tuning and before any test image was scored ([PREREGISTRATION.md](PREREGISTRATION.md)).

The 16-qubit model uses a CZ ring instead of the CNOT ring of the earlier models, whose outputs fade as qubits are added.

## Main result: 10 classes, 10 seeds

| Between the features and the classifier | Weights in the block (4 / 8 / 16) | 4 wide | 8 wide | 16 wide |
|---|---|---|---|---|
| **Circuit, CZ ring** | 8 / 16 / 32 | 94.44 ± 0.27 | 96.16 ± 0.14 | **96.23 ± 0.16** |
| Circuit, CNOT ring (earlier models) | 8 / 16 / 32 | 91.35 ± 1.20 | 94.97 ± 0.31 | 95.65 ± 0.25 |
| Circuit without entanglement | 8 / 16 / 32 | 94.71 ± 0.19 | 96.18 ± 0.16 | 96.24 ± 0.13 |
| Classical block, same size | 8 / 16 / 32 | 94.54 ± 0.29 | 96.07 ± 0.21 | 96.20 ± 0.11 |
| Classical dense layer | 20 / 72 / 272 | 94.59 ± 0.22 | 96.15 ± 0.20 | 96.23 ± 0.20 |
| Nothing | 0 | 94.49 ± 0.40 | 96.14 ± 0.18 | 96.21 ± 0.21 |

*Test accuracy (%), mean ± standard deviation over seeds. A single linear layer on all 256 features scores 96.19 ± 0.15.*

![Test accuracy against the number of qubits](results/accuracy_vs_qubits.png)

| Pre-registered test, CZ ring | Difference in points (95% CI) | Seeds ahead | Holm-corrected p |
|---|---|---|---|
| 16 qubits minus 8 qubits | +0.07 (-0.06, +0.20) | 6 of 10 | 0.95 |
| 16 qubits minus classical block of the same size | +0.03 (-0.04, +0.12) | 7 of 10 | 0.95 |
| 16 qubits minus nothing | +0.03 (-0.12, +0.19) | 4 of 10 | 1.0 |

Under the pre-registered rules, neither "more qubits help" nor "the circuit helps" is supported. The intervals leave room for effects of about 0.2 points at most.

## Secondary results

- **Eight numbers are already enough.** With 8 units, every model except the CNOT circuit comes within 0.15 points of the linear layer that sees all 256 features. There is nothing left for
  16 qubits to gain with these features.
- **The gain from 4 to 8 is not quantum.** It is 1.72 points with the CZ circuit and 1.65 points with nothing in its place.
- **The CNOT circuit does keep improving,** by 0.68 points from 8 to 16 (9 of 10 seeds), but only because it starts lower. At 16 qubits it is 0.58 points behind the
  CZ circuit in 10 of 10 seeds, and it is behind the network without a circuit at every size.
- **Entanglement makes no difference to the CZ circuit.** At 16 qubits, the circuit with its ring minus the one without is -0.01 points (95% CI -0.10 to +0.08).
- **Most of the June gap was training.** The headline CNOT models score 62.19% (4 qubits) and 70.56% (8 qubits). Here the same circuits reach 91.35% and 94.97% with a
  better backbone, a higher learning rate and tuned encoding.
- **The encoding matters for small circuits.** The CZ circuit sees each input only through its cosine, so with angles centred on zero it cannot tell x from -x. Mapping
  inputs to [0, pi] instead raises validation accuracy by 2.5 points at 4 qubits, 0.7 at 8 and 0.2 at 16.
- **Fading outputs slow the CNOT circuit down but do not stop it.** An untuned exploratory run left it at 35% at 16 qubits. Tuned, it trains normally.

## No quantum computer needed

With two layers, each output of the CZ circuit depends on three qubits and equals a short formula in cosines, at any circuit size (`cz_circuit` in `heads.py`). The
CNOT circuit also reduces to a short chain of small matrices. Neither needs a quantum computer, or a 2^16 state vector, so a lead here would not have been a computational advantage.

## Limits

- **The task may be too easy for the question.** The backbone's features limit every model to about 96.2%. A setting with more headroom could still separate the models.
- **The best learning rate was the highest one offered (0.03) for most models.** Checked afterwards on validation images, 0.1 changes the CZ circuit, the same-size block and
  the empty model by -0.1 to +0.3 points, about equally. It adds 0.3 to 1.1 points to the CNOT circuit, which stays behind them, so its scores above are somewhat low.
- Two layers only. Deeper circuits, other encodings and data re-uploading were not tested at 16 qubits.
- One backbone and one split. Seeds vary the heads' starting weights and batch order, so the intervals do not cover other splits or backbones.
- The circuits had 24 settings to tune over and the classical blocks 12, which favours the circuits.
- The test split was also used by other studies in this repository.
- Circuits are computed exactly, without shot or hardware noise.

## Reproducing

```bash
python features.py      # backbone and features, about 8 minutes on an Apple M4
python run.py tune      # 17 minutes on 7 cores
python run.py final     # 3 minutes
python run.py highlr    # the learning rate check
python analyse.py
```

[notebooks/06_vqc_16qubit.ipynb](../../notebooks/06_vqc_16qubit.ipynb) trains the 16-qubit CZ model for seed 0 and runs every test image through the simulated
circuit. It gives the same 96.22% as the formula. Its [confusion matrix](results/seed0_confusion_matrix.png), [scores per class](results/seed0_report.json) and
[validation curve](results/seed0_validation_curve.png) are saved with the other results.

`pytest test_heads.py` checks both circuits and their gradients against `src/quantum.py` at 4, 8 and 16 qubits. All tables are in [results/summary.md](results/summary.md).
