"""Train one model for one seed.

usage: python train.py <head> <seed> [--epochs 50] [--batch 64] [--no-augment] [--pilot] [--out results/final]

--pilot never touches the test images: it trains on 7/8 of the training images and scores the other 1/8.
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from data import load, split
from models import HEADS, Net

HERE = os.path.dirname(os.path.abspath(__file__))


def augment(x, g):
    """One of the eight flips and quarter turns for each image."""
    k = torch.randint(8, (len(x),), generator=g)
    out = torch.empty_like(x)
    for v in range(8):
        i = (k == v).nonzero()[:, 0]
        if len(i):
            z = x[i]
            if v & 1: z = z.flip(3)
            if v & 2: z = z.flip(2)
            if v & 4: z = z.transpose(2, 3)
            out[i] = z
    return out


def batch(X, i):
    return (X[i].float() / 255).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def predict(model, X, idx):
    model.eval()
    out = torch.cat([model(batch(X, i)) for i in idx.split(256)])
    model.train()
    return out


def run(head, seed, epochs, bs, aug, pilot, out):
    name = os.path.join(out, f'{head}_s{seed}')
    if os.path.exists(name + '.json'):
        return
    X, y = load()
    tr, te = split(y, seed)
    if pilot:
        tr = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(seed))]
        te, tr = tr[:len(tr) // 8], tr[len(tr) // 8:]
    torch.manual_seed(seed)
    model = Net(head)                                       # the encoder starts from the same weights in every model
    model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)                 # batch order and augmentation, the same for every model
    steps = math.ceil(len(tr) / bs) * epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    hist, start = [], 0
    if os.path.exists(name + '.ckpt'):
        s = torch.load(name + '.ckpt', weights_only=False)
        model.load_state_dict(s['model']); opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched'])
        g.set_state(s['g']); hist = s['hist']; start = len(hist)
    for ep in range(start, epochs):
        t, loss_sum, hits = time.time(), 0., 0
        for i in tr[torch.randperm(len(tr), generator=g)].split(bs):
            x = batch(X, i)
            logits = model(augment(x, g) if aug else x)
            loss = F.cross_entropy(logits, y[i])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            loss_sum += loss.item() * len(i); hits += (logits.argmax(1) == y[i]).sum().item()
        pred = predict(model, X, te).argmax(1)
        hist.append(dict(train_loss=loss_sum / len(tr), train_acc=hits / len(tr), acc=(pred == y[te]).float().mean().item(), sec=time.time() - t))
        if (ep + 1) % 5 == 0:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), g=g.get_state(), hist=hist), name + '.tmp')
            os.replace(name + '.tmp', name + '.ckpt')
    res = dict(head=head, seed=seed, epochs=epochs, batch=bs, augment=aug, pilot=pilot, n_weights=sum(p.numel() for p in model.parameters()),
               acc=hist[-1]['acc'], max_acc=max(h['acc'] for h in hist),
               recall=[(pred[y[te] == c] == c).float().mean().item() for c in range(10)], history=hist)
    with open(name + '.json', 'w') as f:
        json.dump(res, f)
    print(head, seed, 'done', round(hist[-1]['train_loss'], 4), flush=True)
    if os.path.exists(name + '.ckpt'):
        os.remove(name + '.ckpt')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('head', choices=HEADS); p.add_argument('seed', type=int)
    p.add_argument('--epochs', type=int, default=50); p.add_argument('--batch', type=int, default=64)
    p.add_argument('--no-augment', action='store_true'); p.add_argument('--pilot', action='store_true')
    p.add_argument('--out', default=os.path.join(HERE, 'results', 'final'))
    a = p.parse_args()
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)
    run(a.head, a.seed, a.epochs, a.batch, not a.no_augment, a.pilot, a.out)
