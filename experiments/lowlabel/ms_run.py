"""Train heads with the paper's recipe: python ms_run.py MODE FRACTION HEADS SEED [SEED ...]

MODE   val: report validation accuracy only (pilot draws 900+); test: also score the test split
HEADS  comma-separated names, see ms_model.make_head; NAME@10 trains the head at 10 times the backbone's rate

Recipe from the paper, the same for all heads: Adam, learning rate 1e-4, weight decay 1e-4, batch 64, at most
50 epochs, learning rate reduced on a validation plateau, early stopping, best-validation checkpoint, flips and
small rotations, per-band standardization with training-split statistics.
Not stated and fixed here: plateau factor 0.5 and patience 3, early-stopping patience 10, both on validation accuracy.

All heads of one draw see the same augmented batches, so the frozen layers run once per batch.
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as nnf

from data import CACHE_DIR, low_label_draw, split_indices
from ms_data import augment, band_stats, load_ms
from ms_model import Tail, load_resnet, make_head

HERE = os.path.dirname(os.path.abspath(__file__))
EPOCHS, BS, LR, WD = 50, 64, 1e-4, 1e-4
OUT = os.environ.get('MS_OUT', os.path.join(HERE, 'results', 'ms'))


class Pipeline:
    def __init__(self):
        self.X, y = load_ms()
        self.y_np, self.y = y, torch.from_numpy(y)
        m, s = band_stats(self.X, y)
        self.m, self.s = m.view(1, 13, 1, 1), s.view(1, 13, 1, 1)
        self.prefix, self.layer4 = load_resnet()

    def images(self, idx):
        return (torch.from_numpy(self.X[np.asarray(idx)].astype(np.float32)) - self.m) / self.s

    @torch.no_grad()
    def frozen(self, x):
        with torch.autocast('cpu', dtype=torch.bfloat16):
            return self.prefix(x.to(memory_format=torch.channels_last))

    def cached(self, name, idx):
        """Frozen features of the un-augmented split `name`, computed once."""
        p = os.path.join(CACHE_DIR, f'ms_prefix_{name}.npy')
        if not os.path.exists(p):
            z = torch.cat([self.frozen(self.images(idx[i:i + 256])).to(torch.float16)
                           for i in range(0, len(idx), 256)])
            np.save(p, z.numpy())
        return torch.from_numpy(np.load(p))


@torch.no_grad()
def predict(tail, z, bs=512):
    tail.eval()
    return torch.cat([tail(z[i:i + bs].to(torch.bfloat16)).argmax(1) for i in range(0, len(z), bs)])


def run_draw(P, names, frac, seed, val, test):
    tr, va, te = split_indices(P.y_np)
    idx = low_label_draw(P.y_np, tr, frac, seed)
    yva = P.y[torch.from_numpy(va)]
    x_all, y_all = P.images(idx), P.y[torch.from_numpy(idx)]
    g = torch.Generator().manual_seed(90_000 + seed)
    runs = {}
    for n in names:
        torch.manual_seed(7_000 + seed)
        base, _, mult = n.partition('@')
        tail = Tail(P.layer4, make_head(base))
        opt = torch.optim.Adam([{'params': tail.layer4.parameters()},
                                {'params': tail.head.parameters(), 'lr': LR * float(mult or 1)}], lr=LR, weight_decay=WD)
        runs[n] = dict(tail=tail, opt=opt, best=-1.0, wait=0, hist=[], done=False,
                       sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=3))
    for ep in range(EPOCHS):
        live = [r for r in runs.values() if not r['done']]
        if not live:
            break
        for r in live:
            r['tail'].train()
            r['ok'] = 0
        order = torch.randperm(len(idx), generator=g)
        for i in range(0, len(idx), BS):
            j = order[i:i + BS]
            z, yb = P.frozen(augment(x_all[j], g)), y_all[j]
            for r in live:
                out = r['tail'](z)
                nnf.cross_entropy(out, yb).backward()
                r['opt'].step()
                r['opt'].zero_grad()
                r['ok'] += (out.argmax(1) == yb).sum().item()
        for r in live:
            acc = (predict(r['tail'], val) == yva).float().mean().item()
            r['hist'].append((r['ok'] / len(idx), acc))
            r['sched'].step(acc)
            if acc > r['best']:
                r.update(best=acc, wait=0, epoch=ep, state=copy.deepcopy(r['tail'].state_dict()))
            else:
                r['wait'] += 1
                r['done'] = r['wait'] >= 10
    res = {}
    z_lab = torch.cat([P.frozen(x_all[i:i + 256]) for i in range(0, len(idx), 256)])
    for n, r in runs.items():
        r['tail'].load_state_dict(r['state'])
        res[n] = {'val': r['best'], 'epoch': r['epoch'] + 1, 'epochs_run': len(r['hist']),
                  'train_running': r['hist'][r['epoch']][0], 'history': r['hist'],
                  'train_clean': (predict(r['tail'], z_lab) == y_all).float().mean().item(),
                  'head_weights': sum(p.numel() for p in r['tail'].head.parameters())}
        if test is not None:
            res[n]['test'] = (predict(r['tail'], test) == P.y[torch.from_numpy(te)]).float().mean().item()
    return res


if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get('THREADS', 1)))
    mode, frac, names, seeds = sys.argv[1], float(sys.argv[2]), sys.argv[3].split(','), [int(s) for s in sys.argv[4:]]
    P = Pipeline()
    _, va, te = split_indices(P.y_np)
    val, test = P.cached('val', va), P.cached('test', te) if mode == 'test' else None
    os.makedirs(OUT, exist_ok=True)
    for seed in seeds:
        path = os.path.join(OUT, f'{mode}_{frac}_{seed}.json')
        old = json.load(open(path)) if os.path.exists(path) else {}
        todo = [n for n in names if n not in old]
        if not todo:
            continue
        t0 = time.time()
        old.update(run_draw(P, todo, frac, seed, val, test))
        json.dump(old, open(path + '.tmp', 'w'))
        os.replace(path + '.tmp', path)
        print(mode, frac, seed, f'{time.time() - t0:.0f}s', ' '.join(
            f"{n}={100 * old[n].get('test', old[n]['val']):.2f}(ep{old[n]['epoch']})" for n in todo), flush=True)
