"""Final runs on the test split: python run_final.py FEATURES HEAD FRACTION [shared]

20 label draws (seeds 0-19), hyper-parameters fixed by tune.py. With `shared`, every head instead uses
one untuned recipe (Adam, learning rate 1e-3, no weight decay), as in a typical single-recipe comparison.
"""
import json
import os
import sys
import time

import numpy as np
import torch

from data import CACHE_DIR, load_labels, low_label_draw, split_indices
from heads import accuracy, train_heads

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = list(range(20))

if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get('THREADS', 1)))
    feats, kind, frac = sys.argv[1], sys.argv[2], float(sys.argv[3])
    shared = 'shared' in sys.argv[4:]
    out = os.path.join(HERE, 'results', 'final', f"{'shared_' if shared else ''}{feats}_{kind}_{frac}.json")
    if os.path.exists(out):
        sys.exit()
    if shared:
        hp = {'lr': 1e-3, 'wd': 0.0, 'mult': 1.0}
    else:
        hp = json.load(open(os.path.join(HERE, 'results', 'tune', f'{feats}_{kind}_{frac}.json')))
    t0 = time.time()
    y_np = load_labels()
    tr, _, te = split_indices(y_np)
    F = torch.from_numpy(np.load(os.path.join(CACHE_DIR, f'feat_{feats}.npy')))
    y = torch.from_numpy(y_np)
    idx = torch.stack([torch.from_numpy(low_label_draw(y_np, tr, frac, s)) for s in SEEDS])
    M = len(SEEDS)
    heads = train_heads(kind, F, y, idx, SEEDS, torch.full((M,), hp['lr']), torch.full((M,), hp['wd']),
                        torch.full((M,), hp['mult']), cosine=not shared)
    test, train = accuracy(heads, F, y, torch.from_numpy(te)), accuracy(heads, F, y, idx)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({'lr': hp['lr'], 'wd': hp['wd'], 'mult': hp['mult'], 'n_labels': idx.shape[1],
               'n_weights': heads.n_weights(), 'seeds': SEEDS, 'test_acc': test.tolist(),
               'train_acc': train.tolist()}, open(out, 'w'), indent=1)
    print(out.split('/')[-1], f'{100 * test.mean():.2f} +- {100 * test.std(ddof=1):.2f}',
          f'{time.time() - t0:.0f}s', flush=True)
