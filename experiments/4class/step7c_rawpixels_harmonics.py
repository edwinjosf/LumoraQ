"""Step 7c: classical twins with the VQC's frequency content.

A 3-layer re-uploading VQC is a trigonometric polynomial with frequencies up to 3 in each scaled
input. These classical models get the same frequencies (cos/sin of k * s * x, k = 1..3, trainable
per-pixel scale s), so any remaining VQC edge cannot come from the encoding's frequency content.
A weight-matched version is not possible without a 1-unit bottleneck, so sizes are listed:
  harm_h1 : 96 features -> Linear(96,1)-tanh-Linear(1,4)       (121 weights, matched but 1-unit)
  harm_h3 : 96 features -> Linear(96,3)-tanh-Linear(3,4)       (322 weights, 2.6x the VQC)
  harm_lin: 96 features -> Linear(96,4)                         (404 weights, 3.3x the VQC)
Same data, seeds 0-4, and grid as step 7b (lr {1e-2,3e-2,1e-1,3e-1} x epochs {25,100,300}).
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
SEEDS = [0, 1, 2, 3, 4]


class Harm(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(16))
        self.k = torch.tensor([1.0, 2.0, 3.0])
        self.net = nn.Linear(96, 4) if h == 0 else nn.Sequential(nn.Linear(96, h), nn.Tanh(), nn.Linear(h, 4))

    def forward(self, x):
        a = (x * self.scale).unsqueeze(-1) * self.k          # [B,16,3]
        return self.net(torch.cat([torch.cos(a), torch.sin(a)], -1).flatten(1))


def main():
    X, y = load_all()
    tr, va, te = split_indices(y)
    classes = json.load(open(os.path.join(OUT_DIR, 'step1_subset_ranking.json')))['picked']['hard']
    (Xtr, ytr), (Xva, yva), (Xte, yte) = [subset(X, y, i, classes) for i in (tr, va, te)]
    Ptr, Pva, Pte = R.prep(Xtr), R.prep(Xva), R.prep(Xte)
    mu, sd = Ptr.mean(0), Ptr.std(0) + 1e-6
    Ptr, Pva, Pte = (Ptr - mu) / sd, (Pva - mu) / sd, (Pte - mu) / sd
    rows = []
    for kind, h in (('harm_h1', 1), ('harm_h3', 3), ('harm_lin', 0)):
        for s in SEEDS:
            t0 = time.time()
            best = None
            for ep in EPOCHS:
                R.EPOCHS = ep
                for lr in LRS:
                    m = Harm(h)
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
            save_json({'subset': 'hard', 'classes': classes, 'rows': rows}, 'extra_rawpixels_harmonics.json')


if __name__ == '__main__':
    main()
