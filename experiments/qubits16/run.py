"""Tune and run every head on the cached features.

    python run.py tune      # validation images only, tuning seeds 900-902 -> results/tuning.json
    python run.py final     # best settings, seeds 0-9, test images scored once per run -> results/final.json
    python run.py highlr    # added after the results: chosen settings at learning rate 0.1, validation only
"""
import itertools
import json
import os
import sys
import time

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', '4class')]
from step2_sweep import train_head  # noqa: E402  (AdamW, OneCycle, 20 epochs, batch 256, best validation epoch)
from heads import BLOCKS, CIRCUITS, Head  # noqa: E402

RES = os.path.join(HERE, 'results')
FEATURES = os.path.join(HERE, '..', '..', 'checkpoints', 'qubits16', 'features.pt')
WIDTHS = (16, 8, 4)
LRS = (1e-3, 3e-3, 1e-2, 3e-2)
TUNE_SEEDS, SEEDS = (900, 901, 902), tuple(range(10))


def grid(block):
    if block == 'linear':
        return [{'lr': lr} for lr in LRS]
    inits = ('uniform', 'small') if block in CIRCUITS else ('uniform',)
    return [{'lr': lr, 'encoding': e, 'init': i} for lr, e, i in itertools.product(LRS, ('unit', 'half', 'shift'), inits)]


def job(task):
    block, width, cfg, seed, test = task
    torch.set_num_threads(1)
    d = torch.load(FEATURES, mmap=True, weights_only=True)
    t = time.time()
    torch.manual_seed(seed)
    head = nn.Linear(256, 10) if block == 'linear' else Head(block, width, cfg['encoding'], cfg['init'])
    val, _ = train_head(head, d['train'], d['ytr'], d['val'], d['yva'], cfg['lr'], seed=seed)
    r = {'block': block, 'width': width, 'seed': seed, **cfg, 'val_acc': val, 'seconds': round(time.time() - t, 1),
         'weights': sum(p.numel() for p in head.parameters()),
         'middle_weights': 0 if block == 'linear' else head.middle_weights()}
    if test:
        head.eval()
        with torch.no_grad():
            pred = head(d['test']).argmax(1)
        r['test_acc'] = (pred == d['yte']).float().mean().item()
        r['recall'] = [(pred[d['yte'] == c] == c).float().mean().item() for c in range(10)]
    return r


def run(tasks, name):
    tasks.sort(key=lambda t: (t[0] != 'cnot', -t[1]))          # slowest first
    t, out = time.time(), []
    with torch.multiprocessing.get_context('spawn').Pool(int(os.environ.get('WORKERS', 6))) as pool:
        for r in pool.imap_unordered(job, tasks):
            out.append(r)
            if len(out) % 50 == 0 or len(out) == len(tasks):
                print(f'{len(out)}/{len(tasks)}  {time.time() - t:.0f}s', flush=True)
    out.sort(key=lambda r: (r['block'], r['width'], r['lr'], r.get('encoding', ''), r.get('init', ''), r['seed']))
    with open(os.path.join(RES, name), 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r) for r in out) + '\n]\n')


def models():
    return [(b, w) for b in BLOCKS for w in WIDTHS] + [('linear', 256)]


def best_settings():
    """Highest mean validation accuracy over the tuning seeds."""
    runs = json.load(open(os.path.join(RES, 'tuning.json')))
    best = {}
    for b, w in models():
        def score(c):
            return sum(r['val_acc'] for r in runs if (r['block'], r['width']) == (b, w) and all(r[k] == v for k, v in c.items()))
        best[b, w] = max(grid(b), key=score)
    return best


if __name__ == '__main__':
    if sys.argv[1] == 'tune':
        run([(b, w, c, s, False) for b, w in models() for c in grid(b) for s in TUNE_SEEDS], 'tuning.json')
    elif sys.argv[1] == 'highlr':
        run([(b, w, {**c, 'lr': .1}, s, False) for (b, w), c in best_settings().items() if b != 'linear' for s in TUNE_SEEDS], 'high_lr.json')
    elif sys.argv[1] == 'final':
        run([(b, w, c, s, True) for (b, w), c in best_settings().items() for s in SEEDS], 'final.json')
