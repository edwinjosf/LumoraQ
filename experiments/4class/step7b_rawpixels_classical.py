"""Step 7b: is the raw-pixel VQC result a tuning artefact? Stronger classical baselines, same data.

All models ~110-130 weights, hard subset, 4x4 greyscale standardised pixels, 3 seeds, selection on
validation over learning rate {1e-2, 3e-2, 1e-1, 3e-1} and epochs {25, 100, 300}:
  mlp_tanh  : Linear(16,6)-tanh-Linear(6,4)                                       (130 weights)
  mlp_relu  : Linear(16,6)-ReLU-Linear(6,4)                                       (130 weights)
  fourier   : trainable per-pixel scale s; features [cos(s x), sin(s x)] (32);
              Linear(32,3)-tanh-Linear(3,4)                    (16 + 99 + 16 = 131 weights)
              This mirrors the VQC's angle encoding (RY/RZ rotations give sines and cosines
              of the scaled inputs), the classical twin suggested by the dequantization work
              of Sweke et al. (Quantum 9, 1640, 2025).
usage: python step7b_rawpixels_classical.py
"""
import json
import os
import time

import torch
import torch.nn as nn

from common import OUT_DIR, load_all, n_params, save_json, split_indices, subset
import step7_rawpixels as R

LRS = [1e-2, 3e-2, 1e-1, 3e-1]
EPOCHS = [25, 100, 300]


class Fourier(nn.Module):
    def __init__(self, h=3):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(16))
        self.net = nn.Sequential(nn.Linear(32, h), nn.Tanh(), nn.Linear(h, 4))

    def forward(self, x):
        a = x * self.scale
        return self.net(torch.cat([torch.cos(a), torch.sin(a)], 1))


def main():
    X, y = load_all()
    tr, va, te = split_indices(y)
    classes = json.load(open(os.path.join(OUT_DIR, 'step1_subset_ranking.json')))['picked']['hard']
    (Xtr, ytr), (Xva, yva), (Xte, yte) = [subset(X, y, i, classes) for i in (tr, va, te)]
    Ptr, Pva, Pte = R.prep(Xtr), R.prep(Xva), R.prep(Xte)
    mu, sd = Ptr.mean(0), Ptr.std(0) + 1e-6
    Ptr, Pva, Pte = (Ptr - mu) / sd, (Pva - mu) / sd, (Pte - mu) / sd
    makers = {'mlp_tanh': lambda: R.MLP(6),
              'mlp_relu': lambda: nn.Sequential(nn.Linear(16, 6), nn.ReLU(), nn.Linear(6, 4)),
              'fourier': lambda: Fourier(3)}
    rows = []
    for kind, make in makers.items():
        for s in R.SEEDS:
            t0 = time.time()
            best = None
            for ep in EPOCHS:
                R.EPOCHS = ep
                for lr in LRS:
                    m = make()
                    v = R.train(m, Ptr, ytr, Pva, yva, lr, s)
                    if best is None or v > best[0]:
                        best = (v, lr, ep, m)
            v, lr, ep, m = best
            m.eval()
            with torch.no_grad():
                acc = (m(Pte).argmax(1) == yte).float().mean().item()
            rows.append({'kind': kind, 'seed': s, 'lr': lr, 'epochs': ep, 'val_acc': v, 'test_acc': acc,
                         'params': n_params(m)})
            print(f'  {kind:8s} seed {s}: lr {lr:g} ep {ep}  val {v:.4f}  TEST {acc:.4f}  params {n_params(m)}  '
                  f'({time.time() - t0:.0f}s)', flush=True)
            save_json({'subset': 'hard', 'classes': classes, 'rows': rows}, 'extra_rawpixels_classical' + os.environ.get('OUTTAG', '') + '.json')


if __name__ == '__main__':
    main()
