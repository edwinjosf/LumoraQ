"""Step 7: tiny models on raw pixels, no CNN. Hard 4-class subset.

Each image -> greyscale -> 4x4 average pool -> 16 numbers, standardised with train statistics.
  vqc : 8 qubits, data re-uploading: per layer, RY(x_2q) RZ(x_2q+1) on qubit q (feature scaling
        trainable per feature), then StronglyEntanglingLayers (1 layer, 24 weights);
        <Z_i> -> Linear(8, 4)
  mlp : Linear(16, h) -> tanh -> Linear(h, 4), h chosen to match the VQC's weight count
Both: AdamW, OneCycle, 25 epochs, batch 256; lr chosen on validation from {1e-2, 3e-2};
3 seeds; test evaluated once per run.

usage: [EPOCHS=25] [LRS=1e-2,3e-2] python step7_rawpixels.py [layers]
"""
import os
import sys
import time

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import load_all, n_params, save_json, split_indices, subset
import json
from common import OUT_DIR

NQ = 8
EPOCHS = int(os.environ.get('EPOCHS', 25))
LRS = [float(v) for v in os.environ.get('LRS', '1e-2,3e-2').split(',')]
SEEDS = [int(v) for v in os.environ.get('SEEDS', '0,1,2').split(',')]


def prep(X):
    g = X.float().mean(1, keepdim=True) / 255.0             # greyscale
    return F.avg_pool2d(g, 16).flatten(1)                   # 64x64 -> 4x4 -> 16


class VQC(nn.Module):
    def __init__(self, layers):
        super().__init__()
        dev = qml.device('default.qubit', wires=NQ)

        @qml.qnode(dev, interface='torch', diff_method='backprop')
        def circ(inputs, weights):
            for l in range(layers):
                for q in range(NQ):
                    qml.RY(inputs[..., 2 * q], wires=q)
                    qml.RZ(inputs[..., 2 * q + 1], wires=q)
                qml.StronglyEntanglingLayers(weights[l:l + 1], wires=range(NQ))
            return [qml.expval(qml.PauliZ(i)) for i in range(NQ)]
        self.q = qml.qnn.TorchLayer(circ, {'weights': (layers, NQ, 3)})
        self.scale = nn.Parameter(torch.ones(16))
        self.post = nn.Linear(NQ, 4)

    def forward(self, x):
        z = self.q(x * self.scale)
        if z.dim() == 1:
            z = z.unsqueeze(0)
        return self.post(z.float())


class MLP(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, h), nn.Tanh(), nn.Linear(h, 4))

    def forward(self, x):
        return self.net(x)


def train(model, Xtr, ytr, Xva, yva, lr, seed, bs=256):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = EPOCHS * ((len(ytr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    best, state = -1, None
    for ep in range(EPOCHS):
        model.train()
        order = torch.randperm(len(ytr), generator=g)
        for i in range(0, len(ytr), bs):
            j = order[i:i + bs]
            loss = F.cross_entropy(model(Xtr[j]), ytr[j])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            va = (model(Xva).argmax(1) == yva).float().mean().item()
        if va > best:
            best, state = va, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return best


def main(layers):
    X, y = load_all()
    tr, va, te = split_indices(y)
    classes = json.load(open(os.path.join(OUT_DIR, 'step1_subset_ranking.json')))['picked']['hard']
    (Xtr, ytr), (Xva, yva), (Xte, yte) = [subset(X, y, i, classes) for i in (tr, va, te)]
    Ptr, Pva, Pte = prep(Xtr), prep(Xva), prep(Xte)
    mu, sd = Ptr.mean(0), Ptr.std(0) + 1e-6
    Ptr, Pva, Pte = (Ptr - mu) / sd, (Pva - mu) / sd, (Pte - mu) / sd
    nq = n_params(VQC(layers))
    h = max(1, round((nq - 4) / 21))           # 16h + h + 4h + 4 = 21h + 4
    print(f'hard {classes}: train {len(ytr)}  VQC weights {nq}  MLP h={h} weights {n_params(MLP(h))}', flush=True)
    rows = []
    for kind, make in (('mlp', lambda: MLP(h)), ('vqc', lambda: VQC(layers))):
        for s in SEEDS:
            t0 = time.time()
            best = None
            for lr in LRS:
                m = make()
                v = train(m, Ptr, ytr, Pva, yva, lr, s)
                if best is None or v > best[0]:
                    best = (v, lr, m)
            v, lr, m = best
            m.eval()
            with torch.no_grad():
                acc = (m(Pte).argmax(1) == yte).float().mean().item()
            rows.append({'kind': kind, 'seed': s, 'lr': lr, 'val_acc': v, 'test_acc': acc, 'params': n_params(m)})
            print(f'  {kind} seed {s}: lr {lr:g}  val {v:.4f}  TEST {acc:.4f}  params {n_params(m)}  '
                  f'({time.time() - t0:.0f}s)', flush=True)
            save_json({'subset': 'hard', 'classes': classes, 'layers': layers, 'epochs': EPOCHS, 'rows': rows},
                      f'extra_rawpixels_L{layers}' + ('' if EPOCHS == 25 else f'_e{EPOCHS}') + os.environ.get('OUTTAG', '') + '.json')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
