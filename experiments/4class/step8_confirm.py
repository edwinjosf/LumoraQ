"""Step 8: confirmation study of the raw-pixel VQC lead (see PREREGISTRATION_step8.md).

One job = (config, seed). A config is a 4-class subset and an image size s (grey, s x s average pool).
For each job:
  * the fixed test split of common.split_indices is kept; train/val are re-drawn from the pooled
    train+val images with the seed (stratified, same 70:15 proportions), so seeds vary the data,
    the initialisation and the batch order;
  * the VQC (qsim.FastVQC, 8 qubits, 3 re-uploading layers) and every classical model are tuned on
    validation only, then evaluated once on test.
Results: results/confirm/<config>_s<seed>.json

usage: python step8_confirm.py <config>[,<config>...] <seed_from> <seed_to> [workers]
configs: hard4 hard6 hard8 median4 easy4 randA4 randB4
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SUBSETS = {
    'hard': ['AnnualCrop', 'HerbaceousVegetation', 'Pasture', 'PermanentCrop'],
    'median': ['Forest', 'HerbaceousVegetation', 'Highway', 'Pasture'],
    'easy': ['Forest', 'Highway', 'Residential', 'SeaLake'],
    # drawn with np.random.RandomState(2026) from the other 207 four-class subsets, before any run
    'randA': ['AnnualCrop', 'Forest', 'Highway', 'SeaLake'],
    'randB': ['AnnualCrop', 'Forest', 'PermanentCrop', 'SeaLake'],
}
CONFIGS = {f'{k}{s}': (k, s) for k in SUBSETS for s in (4, 6, 8)}
OUT = os.path.join(HERE, 'results', 'confirm')
FEAT_CACHE = os.path.join(HERE, '..', '..', 'data', 'confirm_feats_{}.pt')

VQC_LRS = [3e-2, 1e-1]
VQC_EPOCHS = int(os.environ.get('VQC_EPOCHS', 100))
CL_LRS = [3e-3, 1e-2, 3e-2, 1e-1]
CL_WDS = [1e-4, 1e-2]
CL_EPOCHS = 100
BS = 256


# --------------------------------------------------------------------------- data
def features(size):
    """Grey s x s average-pooled images, all 27k, plus labels and the fixed split (cached)."""
    path = FEAT_CACHE.format(size)
    if os.path.exists(path):
        return torch.load(path)
    from common import load_all, split_indices
    X, y = load_all()
    out = []
    for i in range(0, len(y), 2000):
        g = X[i:i + 2000].float().mean(1, keepdim=True) / 255.0
        out.append(F.adaptive_avg_pool2d(g, size).flatten(1))
    tr, va, te = split_indices(y)
    d = {'P': torch.cat(out), 'y': y, 'pool': torch.from_numpy(np.concatenate([tr, va])), 'te': torch.from_numpy(te)}
    torch.save(d, path)
    return d


def job_data(subset, size, seed):
    from common import CLASSES
    d = features(size)
    P, y = d['P'], d['y']
    ids = [CLASSES.index(c) for c in SUBSETS[subset]]
    remap = torch.full((len(CLASSES),), -1, dtype=torch.long)
    for k, c in enumerate(ids):
        remap[c] = k
    rs = np.random.RandomState(seed)
    tr, va = [], []
    pool = d['pool'].numpy()
    for c in ids:
        idx = pool[y[pool].numpy() == c].copy()
        rs.shuffle(idx)
        n_va = round(len(idx) * 15 / 85)
        va += list(idx[:n_va]); tr += list(idx[n_va:])
    te_all = d['te'].numpy()
    te = te_all[np.isin(y[te_all].numpy(), ids)]
    tr, va = np.array(tr), np.array(va)
    Xtr, Xva, Xte = P[tr], P[va], P[te]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    f = lambda Z: (Z - mu) / sd
    return (f(Xtr), remap[y[tr]]), (f(Xva), remap[y[va]]), (f(Xte), remap[y[te]])


# --------------------------------------------------------------------------- models
def n_params(m):
    return sum(p.numel() for p in m.parameters())


class MLP(nn.Module):
    def __init__(self, Fin, h, act):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(Fin, h), act(), nn.Linear(h, 4))

    def forward(self, x):
        return self.net(x)


class CosSin(nn.Module):
    """cos/sin(s x) features (trainable per-feature frequency) -> h tanh -> 4: the 'quantum-like'
    classical twin that was the strongest matched model in step 7."""
    def __init__(self, Fin, h):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(Fin))
        self.net = nn.Sequential(nn.Linear(2 * Fin, h), nn.Tanh(), nn.Linear(h, 4))

    def forward(self, x):
        z = x * self.scale
        return self.net(torch.cat([torch.cos(z), torch.sin(z)], 1))


class SmallCNN(nn.Module):
    """conv3x3(1 -> c) -> ReLU -> adaptive avg pool 2x2 -> Linear(4c, 4). 26c + 4 weights."""
    def __init__(self, size, c):
        super().__init__()
        self.size = size
        self.conv = nn.Conv2d(1, c, 3, padding=1)
        self.fc = nn.Linear(4 * c, 4)

    def forward(self, x):
        z = F.relu(self.conv(x.view(-1, 1, self.size, self.size)))
        return self.fc(F.adaptive_avg_pool2d(z, 2).flatten(1))


def closest(make, lo, hi, target):
    best = None
    for h in range(lo, hi + 1):
        k = n_params(make(h))
        if best is None or abs(k - target) < abs(best[1] - target):
            best = (h, k)
    return best[0]


def matched_models(Fin, size, target):
    h_mlp = closest(lambda h: MLP(Fin, h, nn.Tanh), 1, 64, target)
    h_cs = closest(lambda h: CosSin(Fin, h), 1, 64, target)
    c_cnn = closest(lambda c: SmallCNN(size, c), 1, 64, target)
    return {
        'mlp_tanh': lambda: MLP(Fin, h_mlp, nn.Tanh),
        'mlp_relu': lambda: MLP(Fin, h_mlp, nn.ReLU),
        'cossin': lambda: CosSin(Fin, h_cs),
        'cnn': lambda: SmallCNN(size, c_cnn),
    }


def reference_models(Fin):
    return {
        'mlp64_relu': lambda: MLP(Fin, 64, nn.ReLU),       # unmatched, ~10x the weights
        'logreg': lambda: nn.Linear(Fin, 4),
    }


# --------------------------------------------------------------------------- training
def train(model, Xtr, ytr, Xva, yva, lr, wd, epochs, seed, eval_every=1):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((len(ytr) + BS - 1) // BS)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    best, state = -1.0, None
    for ep in range(epochs):
        model.train()
        order = torch.randperm(len(ytr), generator=g)
        for i in range(0, len(ytr), BS):
            j = order[i:i + BS]
            loss = F.cross_entropy(model(Xtr[j]), ytr[j])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                va = (model(Xva).argmax(1) == yva).float().mean().item()
            if va > best:
                best, state = va, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return best


def tune(make, data, lrs, wds, epochs, seed, eval_every=1):
    (Xtr, ytr), (Xva, yva), (Xte, yte) = data
    best = None
    for lr in lrs:
        for wd in wds:
            torch.manual_seed(seed)
            m = make()
            v = train(m, Xtr, ytr, Xva, yva, lr, wd, epochs, seed, eval_every)
            if best is None or v > best[0]:
                best = (v, lr, wd, m)
    v, lr, wd, m = best
    m.eval()
    with torch.no_grad():
        pred = m(Xte).argmax(1)
    return {'val_acc': v, 'test_acc': (pred == yte).float().mean().item(), 'lr': lr, 'wd': wd,
            'params': n_params(m), 'test_pred': pred.tolist()}, m


def svm(data, seed):
    from sklearn.svm import SVC
    (Xtr, ytr), (Xva, yva), (Xte, yte) = data
    Fin = Xtr.shape[1]
    best = None
    for C in (0.3, 1, 3, 10, 30, 100):
        for gm in (0.3, 1, 3):
            m = SVC(C=C, gamma=gm / Fin, kernel='rbf', random_state=seed).fit(Xtr.numpy(), ytr.numpy())
            v = (m.predict(Xva.numpy()) == yva.numpy()).mean()
            if best is None or v > best[0]:
                best = (v, C, gm, m)
    v, C, gm, m = best
    pred = m.predict(Xte.numpy())
    return {'val_acc': float(v), 'test_acc': float((pred == yte.numpy()).mean()), 'C': C,
            'gamma_x_F': gm, 'n_support': int(m.n_support_.sum()), 'test_pred': pred.tolist()}


def run_job(cfg, seed):
    path = os.path.join(OUT, f'{cfg}_s{seed}.json')
    if os.path.exists(path):
        return path
    torch.set_num_threads(1)
    from qsim import FastVQC
    subset, size = CONFIGS[cfg]
    data = job_data(subset, size, seed)
    Fin = size * size
    t0 = time.time()
    res = {'config': cfg, 'subset': subset, 'classes': SUBSETS[subset], 'size': size, 'seed': seed,
           'n_train': len(data[0][1]), 'n_val': len(data[1][1]), 'n_test': len(data[2][1]),
           'test_labels': data[2][1].tolist(), 'models': {}}
    vqc_res, vqc = tune(lambda: FastVQC(Fin), data, VQC_LRS, [1e-4], VQC_EPOCHS, seed)
    res['models']['vqc'] = vqc_res
    os.makedirs(os.path.join(OUT, 'vqc_weights'), exist_ok=True)
    torch.save(vqc.state_dict(), os.path.join(OUT, 'vqc_weights', f'{cfg}_s{seed}.pt'))
    target = vqc_res['params']
    for name, make in matched_models(Fin, size, target).items():
        res['models'][name], _ = tune(make, data, CL_LRS, CL_WDS, CL_EPOCHS, seed)
    for name, make in reference_models(Fin).items():
        res['models'][name], _ = tune(make, data, CL_LRS, CL_WDS, CL_EPOCHS, seed)
    res['models']['svm_rbf'] = svm(data, seed)
    res['seconds'] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(path, 'w'))
    summ = '  '.join(f"{k} {v['test_acc'] * 100:.2f}" for k, v in res['models'].items())
    print(f'{cfg} seed {seed} ({res["seconds"]:.0f}s): {summ}', flush=True)
    return path


def _star(a):
    return run_job(*a)


if __name__ == '__main__':
    cfgs = sys.argv[1].split(',')
    s0, s1 = int(sys.argv[2]), int(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    for c in cfgs:                       # build feature caches once, before forking
        features(CONFIGS[c][1])
    jobs = [(c, s) for s in range(s0, s1 + 1) for c in cfgs]
    if workers == 1:
        for j in jobs:
            run_job(*j)
    else:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
            for _ in pool.imap_unordered(_star, jobs):
                pass
