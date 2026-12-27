"""Validation-only check: does the 8-qubit circuit head need longer training? python check_epochs.py FEATURES"""
import json
import os
import sys

import numpy as np
import torch

from data import CACHE_DIR, load_labels, low_label_draw, split_indices
from heads import accuracy, train_heads

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(int(os.environ.get('THREADS', 1)))
feats, draws = sys.argv[1], [900, 901, 902]
y_np = load_labels()
tr, va, _ = split_indices(y_np)
F = torch.from_numpy(np.load(os.path.join(CACHE_DIR, f'feat_{feats}.npy')))
y, va = torch.from_numpy(y_np), torch.from_numpy(va)
idx = torch.stack([torch.from_numpy(low_label_draw(y_np, tr, 0.05, d)) for d in draws])
out = {}
for kind in ('vqc8', 'tanh8'):
    hp = json.load(open(os.path.join(HERE, 'results', 'tune', f'{feats}_{kind}_0.05.json')))
    for epochs in (25, 50, 100, 200):
        h = train_heads(kind, F, y, idx, draws, *(torch.full((3,), hp[k]) for k in ('lr', 'wd', 'mult')),
                        epochs=epochs, cosine=True)
        out[f'{kind}_{epochs}'] = [100 * float(accuracy(h, F, y, i).mean()) for i in (va, idx)]
        print(feats, kind, epochs, 'val %.2f  labelled %.2f' % tuple(out[f'{kind}_{epochs}']), flush=True)
json.dump(out, open(os.path.join(HERE, 'results', f'epochs_{feats}.json'), 'w'), indent=1)
