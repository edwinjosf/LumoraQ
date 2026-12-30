"""Score the trained circuit heads of the two 16-qubit studies on a noisy chip.

    python run.py pilot     # tuning seed 900, validation images only -> results/pilot.json
    python run.py final     # seeds 0-9, test images -> results/final.json

Every head is trained again exactly as in its own study, because the weights were not saved, and must give the test accuracy saved there.
Needs the features of both studies in checkpoints/ (features.py in each).
"""
import json
import os
import subprocess
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')           # one core per worker
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..')
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'qubits16'), os.path.join(HERE, '..', '4class')]
from step2_sweep import train_head  # noqa: E402
from chip import Chip, sample  # noqa: E402
from compile import CIRCUITS  # noqa: E402
from heads import Head  # noqa: E402

RES = os.path.join(HERE, 'results')
CLASSES = {'eurosat': 10, 'resisc45': 45}
FOLDER = {'eurosat': 'qubits16', 'resisc45': 'resisc45'}
COMMIT = {'eurosat': '6c09b5c', 'resisc45': '8f15f84'}      # where each study's results are read from
SHOTS, SCALES, N_CAL = 4096, (1, 2, 5, 10), 200


def saved(dataset, name):
    path = f'experiments/{FOLDER[dataset]}/results/{name}'
    return json.loads(subprocess.run(['git', 'show', f'{COMMIT[dataset]}:{path}'], cwd=ROOT, check=True, capture_output=True, text=True).stdout)


def data(dataset, test):
    d = torch.load(os.path.join(ROOT, 'checkpoints', FOLDER[dataset], 'features.pt'), mmap=True, weights_only=True)
    if not test:
        return d, d['val'], d['yva']
    t = d if dataset == 'eurosat' else torch.load(os.path.join(ROOT, 'checkpoints', 'resisc45', 'test_features.pt'), weights_only=True)
    return d, t['test'], t['yte']


def job(task):
    dataset, kind, n, seed, cfg, expected = task
    torch.set_num_threads(1)
    t0 = time.time()
    d, F, y = data(dataset, expected is not None)
    torch.manual_seed(seed)
    head = Head(kind.removesuffix('_full'), n, cfg['encoding'], cfg['init'], CLASSES[dataset])
    train_head(head, d['train'], d['ytr'], d['val'], d['yva'], cfg['lr'], seed=seed)
    head.eval()
    rng = np.random.default_rng([seed, n, len(kind)])
    cal = rng.permutation(len(d['yva']))[:N_CAL]
    with torch.no_grad():
        exact = (head(F).argmax(1) == y).float().mean().item()
        assert expected is None or abs(exact - expected) < 1e-7, (task, exact)      # the same model as in its study
        angle = [head.pre(v) * head.scale + head.offset for v in (F, d['val'][cal])]
        w = head.w.numpy()

        def acc(z):
            return (head.post(torch.tensor(z, dtype=torch.float32)).argmax(1) == y).float().mean().item()
        z0, c0 = (Chip(kind, n, 0).expz(x, w) for x in angle)
        r = {'dataset': dataset, 'kind': kind, 'n': n, 'seed': seed, 'exact': exact, 'shots_only': acc(sample(z0, SHOTS, rng))}
        for s in SCALES:
            chip = Chip(kind, n, s)
            z, c = (sample(chip.expz(x, w), SHOTS, rng) for x in angle)
            # correction: one straight line per output, fitted on validation images measured on the same chip
            line = [np.polyfit(c0[:, k], c[:, k], 1) for k in range(n)]
            fixed = np.stack([(z[:, k] - b) / a for k, (a, b) in enumerate(line)], 1).clip(-1, 1)
            r[f'x{s}'], r[f'x{s}_corrected'] = acc(z), acc(fixed)
            r[f'x{s}_signal'] = round(float(np.mean([a for a, _ in line])), 4)
    r['seconds'] = round(time.time() - t0, 1)
    return r


def main(stage):
    tasks = []
    for dataset in CLASSES:
        runs = {(r['block'], r['width'], r['seed']): r for r in saved(dataset, 'final.json')}
        for kind, n in CIRCUITS:
            for seed in ((900,) if stage == 'pilot' else range(10)):
                r = runs[kind.removesuffix('_full'), n, seed % 100]
                tasks.append((dataset, kind, n, seed, {k: r[k] for k in ('lr', 'encoding', 'init')}, None if stage == 'pilot' else r['test_acc']))
    tasks.sort(key=lambda t: (t[1] != 'cnot', -t[2]))
    t, out = time.time(), []
    with torch.multiprocessing.get_context('spawn').Pool(int(os.environ.get('WORKERS', 6))) as pool:
        for r in pool.imap_unordered(job, tasks):
            out.append(r)
            if stage == 'pilot':
                print(r, flush=True)
            elif len(out) % 20 == 0:
                print(f'{len(out)}/{len(tasks)}  {time.time() - t:.0f}s', flush=True)       # no test accuracy is shown before all runs are done
    out.sort(key=lambda r: (r['dataset'], r['kind'], r['n'], r['seed']))
    with open(os.path.join(RES, f'{stage}.json'), 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r) for r in out) + '\n]\n')


if __name__ == '__main__':
    main(sys.argv[1])
