"""Step 2: hyper-parameter sweep of the 8-qubit head on each chosen subset (VALIDATION only).

Frozen backbone: backbone features are precomputed for the 8 dihedral views of every
train image (flip/rot90 augmentation), so the head trains fast. Model selection is on
val accuracy; the test split is never used here.
"""
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from common import (CKPT_DIR, OUT_DIR, Backbone, ClassicalHead, QuantumHead, features,
                    load_all, save_json, split_indices, subset)

EPOCHS = int(os.environ.get('HEAD_EPOCHS', 20))


def dihedral(X, k):
    x = X.flip(3) if k >= 4 else X
    return torch.rot90(x, k % 4, (2, 3))


def feature_bank(bb, X):
    return torch.stack([features(bb, dihedral(X, k)) for k in range(8)])  # [8,N,256]


def train_head(head, Ftr, ytr, Fva, yva, lr, epochs=EPOCHS, bs=256, seed=0):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    n = len(ytr)
    steps = epochs * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    best, best_state, hist = -1, None, []
    for ep in range(epochs):
        head.train()
        order = torch.randperm(n, generator=g)
        view = torch.randint(0, 8, (n,), generator=g)
        for i in range(0, n, bs):
            j = order[i:i + bs]
            loss = F.cross_entropy(head(Ftr[view[j], j]), ytr[j])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        head.eval()
        with torch.no_grad():
            va = (head(Fva).argmax(1) == yva).float().mean().item()
        hist.append(va)
        if va > best:
            best = va
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return best, hist


def main(subset_names):
    X, y = load_all()
    tr, va, te = split_indices(y)
    picked = json.load(open(os.path.join(OUT_DIR, 'step1_subset_ranking.json')))['picked']
    bb = Backbone()
    sd = torch.load(os.path.join(CKPT_DIR, 'cnn10_clean.pth'))
    bb.load_state_dict({k[len('backbone.'):]: v for k, v in sd.items() if k.startswith('backbone.')})

    grid = list(itertools.product(['basic', 'strong', 'reupload'], [2, 4, 6],
                                  ['linear', 'direct'], [1e-2]))
    out = {}
    for name in subset_names:
        classes = picked[name]
        Xtr, ytr = subset(X, y, tr, classes)
        Xva, yva = subset(X, y, va, classes)
        Ftr, Fva = feature_bank(bb, Xtr), features(bb, Xva)
        print(f'== {name}: {classes}  train {len(ytr)}  val {len(yva)}', flush=True)
        rows = []
        for ansatz, L, readout, lr in grid:
            head = QuantumHead(4, 8, L, ansatz, readout)
            acc, _ = train_head(head, Ftr, ytr, Fva, yva, lr)
            rows.append({'head': 'quantum', 'ansatz': ansatz, 'layers': L, 'readout': readout,
                         'lr': lr, 'val_acc': acc})
            print(f'  q {ansatz:8s} L{L} {readout:6s} lr{lr:g}  val {acc:.4f}', flush=True)
        for lr in [1e-2]:
            acc, _ = train_head(ClassicalHead(4), Ftr, ytr, Fva, yva, lr)
            rows.append({'head': 'classical8', 'lr': lr, 'val_acc': acc})
            print(f'  classical8 lr{lr:g}  val {acc:.4f}', flush=True)
        out[name] = {'classes': classes, 'rows': rows}
        save_json(out[name], f'step2_sweep_{name}.json')


if __name__ == '__main__':
    main(sys.argv[1:] or ['easy', 'median', 'hard'])
