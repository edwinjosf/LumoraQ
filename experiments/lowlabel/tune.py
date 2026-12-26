"""Tune every head on the same grid, scored on validation images only.

python tune.py FEATURES HEAD     e.g. python tune.py he_224 vqc8
Label draws 900-902 are used for tuning and never reused for the final runs.
"""
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

from data import CACHE_DIR, load_labels, low_label_draw, split_indices
from heads import accuracy, train_heads

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'tune')
LRS, WDS, MULTS = [1e-3, 3e-3, 1e-2, 3e-2], [0.0, 0.3], [1.0, 10.0]
DRAWS, FRACTIONS = [900, 901, 902], [0.05, 0.1, 0.2, 0.3]

if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get('THREADS', 1)))
    feats, kind = sys.argv[1], sys.argv[2]
    fractions = [float(a) for a in sys.argv[3:]] or FRACTIONS
    y_np = load_labels()
    tr, va, _ = split_indices(y_np)
    F = torch.from_numpy(np.load(os.path.join(CACHE_DIR, f'feat_{feats}.npy')))
    y, va = torch.from_numpy(y_np), torch.from_numpy(va)
    grid = list(itertools.product(LRS, WDS, MULTS))
    os.makedirs(OUT, exist_ok=True)
    for frac in fractions:
        path = os.path.join(OUT, f'{feats}_{kind}_{frac}.json')
        done = {}
        if os.path.exists(path):
            old = json.load(open(path))
            done = {tuple(c): a for c, a in zip(old['grid'], old['val_acc'])}
        todo = [c for c in grid if c not in done]
        if not todo:
            continue
        t0 = time.time()
        jobs = [(c, d) for c in todo for d in DRAWS]
        idx = torch.stack([torch.from_numpy(low_label_draw(y_np, tr, frac, d)) for _, d in jobs])
        lr, wd, mult = (torch.tensor([c[k] for c, _ in jobs]) for k in range(3))
        heads = train_heads(kind, F, y, idx, [d for _, d in jobs], lr, wd, mult, cosine=True)
        new = accuracy(heads, F, y, va).reshape(len(todo), len(DRAWS))
        done.update({c: a.tolist() for c, a in zip(todo, new)})
        acc = np.array([done[c] for c in grid])
        best = int(acc.mean(1).argmax())
        json.dump({'grid': grid, 'val_acc': acc.tolist(), 'lr': grid[best][0], 'wd': grid[best][1],
                   'mult': grid[best][2], 'best': float(acc[best].mean())}, open(path, 'w'), indent=1)
        print(feats, kind, frac, grid[best], f'{100 * acc[best].mean():.2f}', f'{time.time() - t0:.0f}s',
              flush=True)
