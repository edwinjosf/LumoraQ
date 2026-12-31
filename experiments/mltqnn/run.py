"""Tune and run every block at both training sizes.

    python run.py tune     # validation images only, seeds 900-902 -> results/tuning.json
    python run.py final    # best settings, seeds 0-19, test images scored once per run -> results/final.json
    python run.py lower    # added afterwards: a learning rate below the grid, validation images only -> results/lower_lr.json
"""
import itertools
import json
import os
import sys
import time

import torch

import data
from model import BLOCKS
from train import fit

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
NETS = os.path.join(os.path.dirname(data.CACHE), 'final')
SHARES = (1.0, 0.1)                                   # 3,000 and 300 training images
GRID = [{'lr': lr, 'alpha': a} for lr, a in itertools.product((.003, .01, .03), (1, 5, 10))]
PAPER = {'lr': .01, 'alpha': 5}                       # their settings for EuroSAT
TUNE_SEEDS, SEEDS = (900, 901, 902), tuple(range(20))


def job(task):
    block, share, cfg, seed, test = task
    torch.set_num_threads(1)
    X, y, part = data.load()
    tr, va = data.draw(y, part, seed, share)
    net, log = fit(block, seed, cfg['lr'], cfg['alpha'], (data.Images(X[tr]), y[tr]), (data.Images(X[va]), y[va]))
    r = {'block': block, 'share': share, **cfg, 'seed': seed, **log}
    r['block_weights'], r['weights'] = net.count()
    if test:
        i = torch.where(part == 2)[0]
        with torch.no_grad():
            hit = torch.cat([net(data.Images(X[j])[:])[0].argmax(1) == y[j] for j in i.split(200)])
        r['test_acc'] = hit.float().mean().item()
        r['test_per_class'] = [round(hit[y[i] == k].float().mean().item(), 4) for k in range(5)]
        torch.save(net.state_dict(), os.path.join(NETS, f"{block}_{share}_{cfg['lr']}_{cfg['alpha']}_{seed}.pt"))
    return r


def key(r):
    return r['block'], r['share'], r['lr'], r['alpha'], r['seed']


def run(tasks, name):
    """Finished runs are kept in a side file, so a stopped run can go on where it was."""
    side = os.path.join(RES, name + '.partial')
    out = [json.loads(s) for s in open(side)] if os.path.exists(side) else []
    done = {key(r) for r in out}
    todo = [t for t in tasks if (t[0], t[1], t[2]['lr'], t[2]['alpha'], t[3]) not in done]
    todo.sort(key=lambda t: -t[1])                    # slow ones first
    os.makedirs(NETS, exist_ok=True)
    data.load()
    t = time.time()
    with torch.multiprocessing.get_context('spawn').Pool(int(os.environ.get('WORKERS', 6))) as pool, open(side, 'a') as f:
        for n, r in enumerate(pool.imap_unordered(job, todo), 1):
            out.append(r)
            f.write(json.dumps(r) + '\n'); f.flush()
            if n % 20 == 0 or n == len(todo):
                print(f'{n}/{len(todo)}  {time.time() - t:.0f}s', flush=True)
    out.sort(key=key)
    with open(os.path.join(RES, name), 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r) for r in out) + '\n]\n')
    os.remove(side)


def best_settings():
    """Highest mean validation accuracy over the tuning seeds, for each block and training size."""
    runs = json.load(open(os.path.join(RES, 'tuning.json')))
    best = {}
    for b, s in itertools.product(BLOCKS, SHARES):
        def score(c):
            v = [r['val_acc'] or 0 for r in runs if (r['block'], r['share'], r['lr'], r['alpha']) == (b, s, c['lr'], c['alpha'])]
            assert len(v) == len(TUNE_SEEDS)
            return sum(v)
        best[b, s] = max(GRID, key=score)
    return best


def final_tasks():
    todo = [(b, s, c) for (b, s), c in best_settings().items()]
    todo += [(b, s, PAPER) for b in ('quantum', 'narrow') for s in SHARES if (b, s, PAPER) not in todo]
    return [(*t, seed, True) for t in todo for seed in SEEDS]


if __name__ == '__main__':
    if sys.argv[1] == 'tune':
        run([(b, s, c, seed, False) for b in BLOCKS for s in SHARES for c in GRID for seed in TUNE_SEEDS], 'tuning.json')
    elif sys.argv[1] == 'final':
        run(final_tasks(), 'final.json')
    elif sys.argv[1] == 'lower':
        run([(b, s, {'lr': .001, 'alpha': c['alpha']}, seed, False) for (b, s), c in best_settings().items()
             if b in ('quantum', 'narrow', 'separable', 'factorised', 'wide', 'cosine') for seed in TUNE_SEEDS], 'lower_lr.json')
