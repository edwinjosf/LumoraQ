"""Train one model for one seed with the paper's recipe.

usage: python train.py <model> <seed> [--epochs 100] [--scaling zscore] [--no-test] [--out results/final]
"""
import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from data import load, split
from models import build

HERE = os.path.dirname(os.path.abspath(__file__))


def channel_stats(X, idx):
    """Mean and standard deviation of every channel over the images idx."""
    s, s2 = torch.zeros(6, dtype=torch.double), torch.zeros(6, dtype=torch.double)
    for i in idx.sort().values.split(500):
        x = X[i].double()
        s += x.mean((2, 3)).sum(0); s2 += (x ** 2).mean((2, 3)).sum(0)
    m = s / len(idx)
    return m.view(1, 6, 1, 1).float(), (s2 / len(idx) - m ** 2).sqrt().view(1, 6, 1, 1).float()


@torch.no_grad()
def predict(model, get, idx):
    model.eval()
    out = torch.cat([model(get(i)) for i in idx.split(256)])
    model.train()
    return out


def run(name, seed, epochs, scaling, test, out):
    path = os.path.join(out, f'{name}_s{seed}.json')
    if os.path.exists(path):
        return
    ck = path[:-5] + '.ckpt'
    X, y = load(scaling)
    tr, va, te = split(y, seed)
    mean, sd = 0., 1.
    if scaling == 'zscore':
        mean, sd = channel_stats(X, tr)

    def get(i):
        return (X[i] - mean) / sd

    torch.manual_seed(seed)
    model = build(name)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    g = torch.Generator().manual_seed(seed)                     # batch order, the same for all models
    hist, best, start = [], {'val': -1}, 0
    if os.path.exists(ck):
        s = torch.load(ck, weights_only=False)
        model.load_state_dict(s['model']); opt.load_state_dict(s['opt'])
        g.set_state(s['g']); torch.set_rng_state(s['rng'])
        hist, best, start = s['hist'], s['best'], s['epoch']
    for ep in range(start, epochs):
        t, loss_sum, hits = time.time(), 0., 0
        for i in tr[torch.randperm(len(tr), generator=g)].split(128):
            logits = model(get(i))
            loss = F.cross_entropy(logits, y[i])
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item() * len(i); hits += (logits.argmax(1) == y[i]).sum().item()
        lv = predict(model, get, va)
        val = (lv.argmax(1) == y[va]).float().mean().item()
        hist.append(dict(train_loss=loss_sum / len(tr), train_acc=hits / len(tr), val_acc=val,
                         val_loss=F.cross_entropy(lv, y[va]).item(), sec=time.time() - t))
        if val > best['val']:
            best = {'val': val, 'epoch': ep + 1, 'model': {k: v.clone() for k, v in model.state_dict().items()}}
        if (ep + 1) % 5 == 0:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), g=g.get_state(), rng=torch.get_rng_state(),
                            hist=hist, best=best, epoch=ep + 1), ck + '.tmp')
            os.replace(ck + '.tmp', ck)
        if (ep + 1) % 10 == 0 or ep == 0:
            print(name, seed, ep + 1, {k: round(v, 4) for k, v in hist[-1].items()}, flush=True)
    res = dict(model=name, seed=seed, scaling=scaling, epochs=epochs, n_weights=sum(p.numel() for p in model.parameters()),
               val_acc=hist[-1]['val_acc'], best_val_acc=best['val'], best_epoch=best['epoch'], history=hist)
    if test:
        for key in ('last', 'best'):
            if key == 'best':
                model.load_state_dict(best['model'])
            pred = predict(model, get, te).argmax(1)
            res[f'test_acc_{key}'] = (pred == y[te]).float().mean().item()
            res[f'test_recall_{key}'] = [(pred[y[te] == c] == c).float().mean().item() for c in range(10)]
    with open(path, 'w') as f:
        json.dump(res, f)
    if os.path.exists(ck):
        os.remove(ck)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model'); p.add_argument('seed', type=int)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--scaling', default='zscore')
    p.add_argument('--no-test', action='store_true')
    p.add_argument('--out', default=os.path.join(HERE, 'results', 'final'))
    a = p.parse_args()
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)
    run(a.model, a.seed, a.epochs, a.scaling, not a.no_test, a.out)
