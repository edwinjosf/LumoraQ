"""Step 5: extra tests of where a quantum model could differ from a classical one.

usage: python step5_extra.py geodiff            # Huang et al. 2021 geometric difference, all 3 subsets
       python step5_extra.py params <subset>     # parameter efficiency of the head's middle block
       python step5_extra.py noise <subset>      # robustness to flipped training labels
       python step5_extra.py noiseheads <subset> # label noise, heads only, 7 more seeds
       python step5_extra.py tenclass            # all 10 classes

Everything uses the same clean split and the same rebuilt 10-class backbone as step 4.
Model selection is on validation only; each reported number is evaluated once on test.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.linalg import eigh
from sklearn.svm import SVC

from common import (CKPT_DIR, CLASSES, OUT_DIR, Backbone, ClassicalHead, QuantumHead, features,
                    load_all, n_params, save_json, split_indices, subset)
from step2_sweep import feature_bank, train_head
import step4_qsvm as Q

SEEDS = [0, 1, 2]
LR = 1e-2
log = lambda s: print(s, flush=True)


# ------------------------------------------------------------------ data
def backbone():
    sd = torch.load(os.path.join(CKPT_DIR, 'cnn10_clean.pth'))
    bb = Backbone()
    bb.load_state_dict({k[len('backbone.'):]: v for k, v in sd.items() if k.startswith('backbone.')})
    return bb


def head_data(classes, tag):
    """Dihedral feature bank for train (head training) + plain val/test features, cached."""
    cache = os.path.join(CKPT_DIR, f'bank_{tag}.pt')
    if os.path.exists(cache):
        return torch.load(cache)
    X, y = load_all()
    tr, va, te = split_indices(y)
    bb = backbone()
    Xtr, ytr = subset(X, y, tr, classes)
    Xva, yva = subset(X, y, va, classes)
    Xte, yte = subset(X, y, te, classes)
    d = {'Ftr': feature_bank(bb, Xtr), 'ytr': ytr, 'Fva': features(bb, Xva), 'yva': yva,
         'Fte': features(bb, Xte), 'yte': yte}
    torch.save(d, cache)
    return d


def picked(name):
    return json.load(open(os.path.join(OUT_DIR, 'step1_subset_ranking.json')))['picked'][name]


class BottleneckOnly(nn.Module):
    """Control: same 256 -> w bottleneck and readout, no middle block at all."""
    def __init__(self, n_classes, width):
        super().__init__()
        self.pre = nn.Sequential(nn.Linear(256, width), nn.BatchNorm1d(width), nn.Tanh())
        self.post = nn.Linear(width, n_classes)

    def forward(self, f):
        return self.post(self.pre(f))


def middle_params(head):
    if isinstance(head, QuantumHead):
        return sum(p.numel() for p in head.q.parameters())
    if isinstance(head, ClassicalHead):
        return sum(p.numel() for p in head.mid.parameters())
    return 0


def run_head(make, d, seed, ytr=None):
    torch.manual_seed(seed)
    head = make()
    ytr = d['ytr'] if ytr is None else ytr
    val, _ = train_head(head, d['Ftr'], ytr, d['Fva'], d['yva'], LR, seed=seed)
    head.eval()
    with torch.no_grad():
        acc = (head(d['Fte']).argmax(1) == d['yte']).float().mean().item()
    return {'seed': seed, 'val_acc': val, 'test_acc': acc, 'total_params': n_params(head),
            'middle_params': middle_params(head)}


# ------------------------------------------------------------------ 1. geometric difference
def sqrtm_psd(K):
    w, V = eigh(K)
    return (V * np.sqrt(np.clip(w, 0, None))) @ V.T


def geometric_difference(KQ, KC, lam):
    """g(K_C || K_Q) = sqrt(|| sqrt(K_Q) (K_C + lam I)^-1 sqrt(K_Q) ||_inf), kernels scaled to trace N
    (Huang et al., Nat. Commun. 12, 2631 (2021), Eq. 5 with regularisation)."""
    N = len(KQ)
    KQ, KC = KQ * N / np.trace(KQ), KC * N / np.trace(KC)
    S = sqrtm_psd(KQ)
    M = S @ np.linalg.solve(KC + lam * np.eye(N), S)
    return float(np.sqrt(np.linalg.eigvalsh((M + M.T) / 2).max()))


def geodiff():
    out = {}
    for name in ('easy', 'median', 'hard'):
        q = json.load(open(os.path.join(OUT_DIR, f'qsvm_{name}.json')))
        cq, cr = q['full']['qsvm']['config'], q['full']['rbf']['config']
        classes, ((Ftr, ytr), (Fva, yva), (Fte, yte)) = Q.load_features(name)
        Ztr, = Q.reduce(Ftr)
        rows = []
        for N in (250, 500, 1000, 2000):
            idx = Q.stratified(ytr, N, seed=0)
            Z = Ztr[idx]
            S = Q.states(Z, cq['bandwidth'], cq['fmap'])
            KQ = Q.qkernel(S, S)
            KR = Q.rbf(Z, Z, cr['gamma'])
            KL = Z @ Z.T + 1.0
            for lam in (1e-3, 1e-2, 1e-1):
                rows.append({'N': len(idx), 'lambda': lam, 'sqrtN': float(np.sqrt(len(idx))),
                             'g_rbf': geometric_difference(KQ, KR, lam),
                             'g_linear': geometric_difference(KQ, KL, lam)})
                log(f'  {name} N={len(idx)} lam={lam}: g(RBF||Q)={rows[-1]["g_rbf"]:.2f}  '
                    f'g(linear||Q)={rows[-1]["g_linear"]:.2f}  sqrt(N)={np.sqrt(len(idx)):.1f}')
        out[name] = {'qsvm_config': cq, 'rbf_config': cr, 'rows': rows}
    save_json(out, 'extra_geodiff.json')


# ------------------------------------------------------------------ 2. parameter efficiency
def params(name):
    classes = picked(name)
    d = head_data(classes, name)
    log(f'{name} {classes}')
    rows = []
    for w in (2, 4, 8):
        cfgs = [('none', 0, lambda w=w: BottleneckOnly(4, w)),
                ('classical', 0, lambda w=w: ClassicalHead(4, width=w))]
        cfgs += [('quantum', L, lambda w=w, L=L: QuantumHead(4, w, L, 'basic', 'linear')) for L in (1, 2, 4)]
        for kind, L, make in cfgs:
            for s in SEEDS:
                t0 = time.time()
                r = run_head(make, d, s)
                r.update({'kind': kind, 'width': w, 'layers': L})
                rows.append(r)
                log(f'  w={w} {kind:9s} L={L}  mid={r["middle_params"]:3d} total={r["total_params"]:5d}  '
                    f'seed {s}: val {r["val_acc"]:.4f} test {r["test_acc"]:.4f}  ({time.time() - t0:.0f}s)')
        save_json({'subset': name, 'classes': classes, 'lr': LR, 'rows': rows}, f'extra_params_{name}.json')


# ------------------------------------------------------------------ 3. label noise
def flip(y, rate, seed, k):
    g = np.random.RandomState(1000 + seed)
    y = y.clone()
    m = g.rand(len(y)) < rate
    shift = torch.from_numpy(g.randint(1, k, len(y)))
    y[torch.from_numpy(m)] = (y[torch.from_numpy(m)] + shift[torch.from_numpy(m)]) % k
    return y


def noise(name):
    classes = picked(name)
    d = head_data(classes, name)
    sweep = json.load(open(os.path.join(OUT_DIR, f'step2_sweep_{name}.json')))
    qcfg = max([r for r in sweep['rows'] if r['head'] == 'quantum' and r['readout'] == 'linear'],
               key=lambda r: r['val_acc'])
    _, ((Ftr, ytr_np), (Fva, yva_np), (Fte, yte_np)) = Q.load_features(name)
    Ztr, Zva, Zte = Q.reduce(Ftr, Fva, Fte)
    log(f'{name} {classes}  VQC config {qcfg["ansatz"]} L{qcfg["layers"]} linear')
    rows = []
    for rate in (0.0, 0.2, 0.4):
        for s in SEEDS:
            yn = flip(d['ytr'], rate, s, 4)
            rec = {'rate': rate, 'seed': s, 'actual_flipped': float((yn != d['ytr']).float().mean())}
            rec['vqc'] = run_head(lambda: QuantumHead(4, 8, qcfg['layers'], qcfg['ansatz'], 'linear'), d, s, yn)
            rec['classical8'] = run_head(lambda: ClassicalHead(4), d, s, yn)
            best, _ = Q.tune(Ztr, yn.numpy(), Zva, yva_np, lambda m: None)
            for m in ('qsvm', 'rbf'):
                p, _, _ = Q.fit_eval(best[m], Ztr, yn.numpy(), Zte, yte_np)
                rec[m] = {'test_acc': float((p == yte_np).mean()), 'config': best[m]}
            rows.append(rec)
            log(f'  noise {rate:.1f} seed {s}: vqc {rec["vqc"]["test_acc"]:.4f}  classical8 '
                f'{rec["classical8"]["test_acc"]:.4f}  qsvm {rec["qsvm"]["test_acc"]:.4f}  rbf {rec["rbf"]["test_acc"]:.4f}')
            save_json({'subset': name, 'classes': classes, 'vqc_config': qcfg, 'rows': rows,
                       'note': 'labels flipped uniformly to another class on train only; val/test clean'},
                      f'extra_noise_{name}.json')


def noiseheads(name):
    """Heads only, more seeds: VQC vs classical8 vs no middle block under 20 % / 40 % flipped labels."""
    classes = picked(name)
    d = head_data(classes, name)
    sweep = json.load(open(os.path.join(OUT_DIR, f'step2_sweep_{name}.json')))
    qcfg = max([r for r in sweep['rows'] if r['head'] == 'quantum' and r['readout'] == 'linear'],
               key=lambda r: r['val_acc'])
    rows = []
    for rate in (0.2, 0.4):
        for s in range(3, 10):
            yn = flip(d['ytr'], rate, s, 4)
            rec = {'rate': rate, 'seed': s,
                   'vqc': run_head(lambda: QuantumHead(4, 8, qcfg['layers'], qcfg['ansatz'], 'linear'), d, s, yn),
                   'classical8': run_head(lambda: ClassicalHead(4), d, s, yn),
                   'none8': run_head(lambda: BottleneckOnly(4, 8), d, s, yn)}
            rows.append(rec)
            log(f'  noise {rate:.1f} seed {s}: vqc {rec["vqc"]["test_acc"]:.4f}  classical8 '
                f'{rec["classical8"]["test_acc"]:.4f}  none8 {rec["none8"]["test_acc"]:.4f}')
            save_json({'subset': name, 'classes': classes, 'vqc_config': qcfg, 'rows': rows},
                      f'extra_noiseheads_{name}.json')


# ------------------------------------------------------------------ 4. ten classes
def tenclass():
    d = head_data(CLASSES, 'ten')
    log(f'10 classes: train {len(d["ytr"])} val {len(d["yva"])} test {len(d["yte"])}')
    rows = []
    for kind, make in [('classical8', lambda: ClassicalHead(10)),
                       ('vqc_L4', lambda: QuantumHead(10, 8, 4, 'basic', 'linear')),
                       ('linear256', lambda: nn.Linear(256, 10))]:
        for s in SEEDS:
            t0 = time.time()
            r = run_head(make, d, s)
            r['kind'] = kind
            rows.append(r)
            log(f'  {kind:10s} seed {s}: val {r["val_acc"]:.4f} test {r["test_acc"]:.4f}  ({time.time() - t0:.0f}s)')
            save_json({'heads': rows}, 'extra_tenclass.json')
    # SVMs on PCA-8 features; tune on a 5000-image stratified sample, refit on full train
    Ftr, ytr = d['Ftr'][0].numpy().astype(np.float64), d['ytr'].numpy()
    Fva, yva = d['Fva'].numpy().astype(np.float64), d['yva'].numpy()
    Fte, yte = d['Fte'].numpy().astype(np.float64), d['yte'].numpy()
    Ztr, Zva, Zte = Q.reduce(Ftr, Fva, Fte)
    sub = Q.stratified(ytr, 5000, seed=0)
    best, sweep = Q.tune(Ztr[sub], ytr[sub], Zva, yva, log)
    svm = {}
    preds = {}
    for m in ('qsvm', 'rbf'):
        p, nsv, conc = Q.fit_eval(best[m], Ztr, ytr, Zte, yte)
        preds[m] = p
        svm[m] = {'config': best[m], 'test_acc': float((p == yte).mean()), 'n_support': nsv, 'train_kernel': conc}
        log(f'  {m}: TEST {svm[m]["test_acc"]:.4f}  cfg {best[m]}')
    svm['mcnemar_qsvm_vs_rbf'] = Q.mcnemar(preds['qsvm'], preds['rbf'], yte)
    log(f'  McNemar {svm["mcnemar_qsvm_vs_rbf"]}')
    save_json({'heads': rows, 'svm': svm, 'svm_tune_n': int(len(sub)), 'svm_sweep': sweep}, 'extra_tenclass.json')


def tenclass_resample():
    """10 classes, QSVM vs RBF SVM refit on 5 random stratified 80 % subsets of the training set."""
    d = head_data(CLASSES, 'ten')
    Ftr, ytr = d['Ftr'][0].numpy().astype(np.float64), d['ytr'].numpy()
    Fva, yva = d['Fva'].numpy().astype(np.float64), d['yva'].numpy()
    Fte, yte = d['Fte'].numpy().astype(np.float64), d['yte'].numpy()
    rows = []
    for r in range(5):
        idx = Q.stratified(ytr, int(0.8 * len(ytr)), seed=500 + r)
        Ztr, Zva, Zte = Q.reduce(Ftr[idx], Fva, Fte)
        sub = Q.stratified(ytr[idx], 5000, seed=r)
        best, _ = Q.tune(Ztr[sub], ytr[idx][sub], Zva, yva, lambda m: None)
        rec = {'resample': r, 'n_train': int(len(idx))}
        preds = {}
        for m in ('qsvm', 'rbf'):
            p, nsv, _ = Q.fit_eval(best[m], Ztr, ytr[idx], Zte, yte)
            preds[m] = p
            rec[m] = {'test_acc': float((p == yte).mean()), 'val_acc': best[m]['val_acc'], 'config': best[m], 'n_support': nsv}
        rec['mcnemar'] = Q.mcnemar(preds['qsvm'], preds['rbf'], yte)
        rows.append(rec)
        log(f'  resample {r}: qsvm {rec["qsvm"]["test_acc"]:.4f}  rbf {rec["rbf"]["test_acc"]:.4f}  {rec["mcnemar"]}')
        save_json({'rows': rows, 'note': '80% stratified train subsets; tuning on 5000 of them; same val/test'},
                  'extra_tenclass_resample.json')


if __name__ == '__main__':
    cmd = sys.argv[1]
    t0 = time.time()
    {'geodiff': geodiff, 'params': lambda: params(sys.argv[2]), 'noise': lambda: noise(sys.argv[2]),
     'noiseheads': lambda: noiseheads(sys.argv[2]),
     'tenclass': tenclass, 'tenclass_resample': tenclass_resample}[cmd]()
    log(f'done in {time.time() - t0:.0f}s')
