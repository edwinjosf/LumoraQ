"""Step 6: re-creation, in the style of Sebastianelli et al. (IEEE JSTARS 15, 565-580, 2022), of the
"CNN + 4-qubit circuit" vs "same CNN + classical layer" comparison on 10-class EuroSAT.

The paper reports 92 % for a CNN with a 4-qubit RealAmplitudes circuit vs 82-83 % for the same CNN with
the circuit replaced by a 16-node dense layer. Its exact layer sizes are not given, so this is a
re-creation of the design, not a replica:

  small LeNet-style CNN (RGB 64x64) -> Linear(-> 4) -> BatchNorm -> [middle block] -> Linear(-> 10)

(BN=0 drops the BatchNorm; without it the 4-unit bottleneck trained from scratch is very
seed-dependent: 15-epoch runs without it gave 28-79 % for every model.)

middle blocks (everything else identical, trained end-to-end from scratch):
  q_realamp  : H, RY(x_i) on 4 qubits, then RealAmplitudes-style trainable RY layer, CNOTs between all
               pairs, trainable RY layer (8 trainable angles) -> 16 basis-state probabilities
  q_noent    : H, RY(x_i) on 4 qubits, no entanglement, no trainable gates -> 16 probabilities
  classical16: tanh -> Linear(4 -> 16) -> ReLU            (the paper's "Classical v1" replacement)
  none       : tanh only (4 numbers go straight to the output layer)

usage: python step6_sebastianelli.py [epochs] [seeds...]
Same clean split, train-only augmentation and optimiser (AdamW, warmup + cosine, best-val epoch)
for every model; test evaluated once per run.
"""
import os
import sys
import time

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import fit, load_all, n_params, predict, save_json, split_indices

NQ = 4


def qlayer(entangle):
    dev = qml.device('default.qubit', wires=NQ)

    @qml.qnode(dev, interface='torch', diff_method='backprop')
    def circ(inputs, weights):
        for q in range(NQ):
            qml.Hadamard(wires=q)
            qml.RY(inputs[..., q], wires=q)
        if entangle:
            for q in range(NQ):
                qml.RY(weights[0, q], wires=q)
            for i in range(NQ):
                for j in range(i + 1, NQ):
                    qml.CNOT(wires=[i, j])
            for q in range(NQ):
                qml.RY(weights[1, q], wires=q)
        return qml.probs(wires=range(NQ))
    shapes = {'weights': (2, NQ)} if entangle else {'weights': (0,)}
    return qml.qnn.TorchLayer(circ, shapes)


class Net(nn.Module):
    def __init__(self, middle, bn=True):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 5), nn.ReLU(), nn.MaxPool2d(2),      # 64 -> 60 -> 30
            nn.Conv2d(16, 32, 5), nn.ReLU(), nn.MaxPool2d(2),     # 30 -> 26 -> 13
            nn.Conv2d(32, 32, 3), nn.ReLU(), nn.MaxPool2d(2),     # 13 -> 11 -> 5
            nn.Flatten())
        self.bn = bn
        self.pre = nn.Sequential(nn.Linear(32 * 5 * 5, NQ), nn.BatchNorm1d(NQ)) if bn else nn.Linear(32 * 5 * 5, NQ)
        self.middle = middle
        if middle in ('q_realamp', 'q_noent'):
            self.q = qlayer(middle == 'q_realamp')
            out = 2 ** NQ
        elif middle == 'classical16':
            self.mid = nn.Linear(NQ, 16)
            out = 16
        else:
            out = NQ
        self.post = nn.Linear(out, 10)

    def forward(self, x):
        a = torch.tanh(self.pre(self.features(x)))
        if self.middle.startswith('q_'):
            z = self.q(a * np.pi / 2).float()
        elif self.middle == 'classical16':
            z = F.relu(self.mid(a))
        else:
            z = a
        return self.post(z)


BN = os.environ.get('BN', '1') == '1'


def main(epochs, seeds):
    X, y = load_all()
    tr, va, te = split_indices(y)
    rows = []
    for middle in ('q_realamp', 'classical16', 'q_noent', 'none'):
        for s in seeds:
            torch.manual_seed(s)
            net = Net(middle, BN)
            t0 = time.time()
            val, hist = fit(net, (X[tr], y[tr]), (X[va], y[va]), epochs,
                            [{'params': net.parameters(), 'lr': 2e-3}], bs=128, seed=s, log=lambda m: None)
            acc = (predict(net, X[te]) == y[te]).float().mean().item()
            rows.append({'middle': middle, 'seed': s, 'val_acc': val, 'test_acc': acc,
                         'trainable_params': n_params(net), 'history': hist})
            print(f'{middle:12s} seed {s}: params {n_params(net)}  val {val:.4f}  TEST {acc:.4f}  '
                  f'({time.time() - t0:.0f}s)', flush=True)
            save_json({'epochs': epochs, 'lr': 2e-3, 'batchnorm': BN, 'rows': rows},
                      f'extra_sebastianelli_e{epochs}{"" if BN else "_nobn"}.json')


if __name__ == '__main__':
    ep = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    main(ep, [int(s) for s in sys.argv[2:]] or [0, 1])
