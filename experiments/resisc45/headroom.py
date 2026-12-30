"""Is there room for a wider middle layer to help on RESISC45? Validation images and classical heads only.

On EuroSAT, 8 numbers already did as well as all 256 features, so 16 qubits had nothing to gain (experiments/qubits16).
Rule, fixed before the first run: the study goes ahead if a linear layer on all 256 features beats the best 8-wide head by at
least 2 points of validation accuracy. Every head gets its best setting, by mean validation accuracy over three tuning seeds.
Circuits are left out on purpose, so that nothing about them is known when the study's plan is written.

usage: python headroom.py     -> results/headroom.json, results/headroom.md
"""
import itertools
import json
import os
import sys
import time

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'qubits16'), os.path.join(HERE, '..', '4class')]
from step2_sweep import train_head  # noqa: E402
from heads import Head  # noqa: E402

FEATURES = os.path.join(HERE, '..', '..', 'checkpoints', 'resisc45', 'features.pt')
LRS, SEEDS, NEEDED = (3e-3, 1e-2, 3e-2, 1e-1), (900, 901, 902), 2.
NAMES = {'none': 'Nothing', 'matched': 'Classical block, same size', 'dense': 'Classical dense layer', 'linear': 'Linear layer on all features'}


def job(task):
    block, width, lr, enc, seed = task
    torch.set_num_threads(1)
    d = torch.load(FEATURES, mmap=True, weights_only=True)
    torch.manual_seed(seed)
    head = nn.Linear(256, 45) if block == 'linear' else Head(block, width, enc, n_classes=45)
    val, hist = train_head(head, d['train'], d['ytr'], d['val'], d['yva'], lr, seed=seed)
    return {'block': block, 'width': width, 'lr': lr, 'encoding': enc, 'seed': seed, 'val_acc': val, 'best_epoch': hist.index(val) + 1}


def main():
    tasks = list(itertools.product(('none', 'matched', 'dense'), (8, 16), LRS, ('unit', 'half', 'shift'), SEEDS))
    tasks += [('linear', 256, lr, '', s) for lr in (1e-3, *LRS) for s in SEEDS]
    t, out = time.time(), []
    with torch.multiprocessing.get_context('spawn').Pool(int(os.environ.get('WORKERS', 6))) as pool:
        for r in pool.imap_unordered(job, tasks):
            out.append(r)
            if len(out) % 40 == 0 or len(out) == len(tasks):
                print(f'{len(out)}/{len(tasks)}  {time.time() - t:.0f}s', flush=True)
    out.sort(key=lambda r: (r['block'], r['width'], r['lr'], r['encoding'], r['seed']))
    with open(os.path.join(HERE, 'results', 'headroom.json'), 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r) for r in out) + '\n]\n')

    best = {}
    for r in out:
        best.setdefault((r['block'], r['width']), {}).setdefault((r['lr'], r['encoding']), []).append(100 * r['val_acc'])
    best = {k: max(((sum(v) / len(v), c, v) for c, v in s.items()), key=lambda q: q[0]) for k, s in best.items()}
    top8 = max(v[0] for (b, w), v in best.items() if w == 8)
    top16 = max(v[0] for (b, w), v in best.items() if w == 16)
    lin = best['linear', 256][0]
    L = ['# RESISC45: is there room for 16 numbers to help?', '', '| Head | Width | Validation accuracy (%) | Seeds | Best setting |', '|---|---|---|---|---|']
    for (b, w), (m, (lr, enc), v) in sorted(best.items(), key=lambda q: (q[0][1], q[0][0])):
        L.append(f'| {NAMES[b]} | {w} | {m:.2f} | {", ".join(f"{x:.2f}" for x in v)} | lr {lr:g}{", " + enc if enc else ""} |')
    L += ['', f'- Linear layer on all features minus the best 8-wide head: **{lin - top8:+.2f} points** (needed: {NEEDED:.0f}). '
          + ('**There is room.**' if lin - top8 >= NEEDED else '**Not enough room.**'),
          f'- Best 16-wide head minus the best 8-wide head: {top16 - top8:+.2f} points.']
    with open(os.path.join(HERE, 'results', 'headroom.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
