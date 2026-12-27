"""End-to-end fine-tuning of ResNet50 (2015 weights, 64 px) with each head at 5% labels.

python finetune.py tune HEAD     3 backbone learning rates, draws 900-901, validation accuracy
python finetune.py final HEAD    chosen rate, draws 0-9, test accuracy
Head hyper-parameters come from the frozen-feature tuning (he_64, 5%).
"""
import json
import math
import os
import sys
import time

import torch

from backbone import ResNet50Features
from data import load_images, low_label_draw, split_indices
from heads import BatchedAdamW, Heads

HERE = os.path.dirname(os.path.abspath(__file__))
EPOCHS, BS, FRAC = 15, 32, 0.05
RATES = [3e-5, 1e-4, 3e-4]


def augment(x, g):
    if torch.rand(1, generator=g) < 0.5:
        x = x.flip(3)
    return torch.rot90(x, int(torch.randint(0, 4, (1,), generator=g)), (2, 3))


def run(kind, X, y, idx, eval_idx, seed, rate, hp):
    g = torch.Generator().manual_seed(90_000 + seed)
    net = ResNet50Features('he', 64).to(memory_format=torch.channels_last)
    head = Heads(kind, [seed])
    opt_h = BatchedAdamW(head.params, *(torch.tensor([hp[k]]) for k in ('lr', 'wd', 'mult')))
    opt_b = torch.optim.AdamW(net.net.parameters(), lr=rate, weight_decay=1e-4)
    steps, t = EPOCHS * math.ceil(len(idx) / BS), 0
    net.train()
    for _ in range(EPOCHS):
        order = idx[torch.randperm(len(idx), generator=g)]
        for i in range(0, len(idx), BS):
            j = order[i:i + BS]
            scale = 0.5 * (1 + math.cos(math.pi * t / steps))
            opt_b.param_groups[0]['lr'] = rate * scale
            with torch.autocast('cpu', dtype=torch.bfloat16):
                f = net(augment(X[j], g))
            loss = torch.nn.functional.cross_entropy(head.forward(f.float()[None])[0], y[j])
            loss.backward()
            opt_b.step()
            opt_b.zero_grad()
            opt_h.step(scale)
            t += 1
    net.eval()
    head.training = False
    ok = 0
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        for i in range(0, len(eval_idx), 256):
            j = eval_idx[i:i + 256]
            f = net(X[j]).float()
            with torch.autocast('cpu', enabled=False):
                ok += (head.forward(f[None])[0].argmax(1) == y[j]).sum().item()
    return ok / len(eval_idx)


if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get('THREADS', os.cpu_count())))
    mode, kind = sys.argv[1], sys.argv[2]
    X, y_np = load_images()
    tr, va, te = split_indices(y_np)
    X, y = torch.from_numpy(X), torch.from_numpy(y_np)
    hp = json.load(open(os.path.join(HERE, 'results', 'tune', f'he_64_{kind}_0.05.json')))
    path = os.path.join(HERE, 'results', 'finetune', f'{mode}_{kind}.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    res = json.load(open(path)) if os.path.exists(path) else {}
    if mode == 'tune':
        jobs = [(d, r) for r in RATES for d in (900, 901)]
    else:
        tuned = json.load(open(path.replace('final_', 'tune_')))
        mean = {r: sum(v for k, v in tuned.items() if k.endswith(f'_{r}')) for r in RATES}
        jobs = [(d, max(mean, key=mean.get)) for d in range(10)]
    ev = torch.from_numpy(va if mode == 'tune' else te)
    for seed, rate in jobs:
        key = f'{seed}_{rate}'
        if key in res:
            continue
        t0 = time.time()
        idx = torch.from_numpy(low_label_draw(y_np, tr, FRAC, seed))
        res[key] = run(kind, X, y, idx, ev, seed, rate, hp)
        json.dump(res, open(path, 'w'), indent=1)
        print(mode, kind, key, f'{100 * res[key]:.2f}', f'{time.time() - t0:.0f}s', flush=True)
