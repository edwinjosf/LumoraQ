"""Step 4: 8-qubit quantum-kernel SVM (QSVM) vs classical RBF SVM on the same frozen features.

usage: python step4_qsvm.py <subset> [--lowdata]

Same clean split, same 4-class subsets and same frozen 10-class backbone as steps 2-3.
Pipeline for every SVM:
    frozen backbone features (256-d)  ->  PCA to 8 dims (fit on train only)  ->  standardise
    ->  kernel  ->  SVC(kernel='precomputed')

Quantum kernel = state fidelity k(x, x') = |<phi(x)|phi(x')>|^2 of an 8-qubit feature map,
computed by exact statevector simulation (no shot noise). Two feature maps are tried:
  * 'ry'  : 2 repetitions of [RY(b * x_i) on every qubit, CNOT ring]   (re-uploading)
  * 'zz'  : 2 repetitions of [H on every qubit, exp(i(sum_i b x_i Z_i + sum_ring b^2 x_i x_j Z_i Z_j))]
            (IQP / ZZ-feature-map form)
b is the kernel bandwidth. Large b makes quantum kernels concentrate (all off-diagonal
values -> ~1/2^8), so b is tuned on validation like the RBF gamma, and the spread of
off-diagonal kernel values is recorded for every setting.

Model selection uses validation only: every (feature map, bandwidth, C) for the QSVM and
every (gamma, C) for the RBF SVM is fit on the training set and scored on validation; the
best setting of each is evaluated once on test. Both get the same number of C values and a
7-point grid for their width parameter (bandwidth b / gamma).

--lowdata additionally trains both SVMs on 1 %, 5 %, 10 % and 25 % of the training set
(5 random stratified draws each), tuning each draw on validation.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.svm import SVC

from common import CKPT_DIR, OUT_DIR, Backbone, features, load_all, save_json, split_indices, subset

NQ = 8
DIM = 2 ** NQ
BANDWIDTHS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
CS = [0.1, 1, 10, 100, 1000]
GAMMA_MULT = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]     # RBF gamma = mult / (n_features * var) = mult / 8
FRACS = [0.01, 0.05, 0.10, 0.25]
DRAWS = [0, 1, 2, 3, 4]


# ------------------------------------------------------------------ statevector simulator
def _apply_1q(psi, U, q):
    """psi: [N, 2]*NQ complex; U: [N,2,2] or [2,2]; apply on qubit q (qubit 0 = most significant)."""
    psi = np.moveaxis(psi, q + 1, -1)
    if U.ndim == 2:
        psi = psi @ U.T
    else:
        shp = psi.shape
        psi = np.einsum('nab,n...b->n...a', U, psi.reshape(shp[0], -1, 2)).reshape(shp)
    return np.moveaxis(psi, -1, q + 1)


def _ry(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2).astype(np.complex128)


def _cnot(psi, c, t):
    psi = psi.copy()
    idx = [slice(None)] * (NQ + 1)
    idx[c + 1] = 1
    sub = psi[tuple(idx)]                       # control = 1 block, target axis shifts by one if t > c
    ta = t if t < c else t - 1
    psi[tuple(idx)] = np.flip(sub, axis=ta + 1)
    return psi


_bits = ((np.arange(DIM)[:, None] >> (NQ - 1 - np.arange(NQ))[None, :]) & 1)  # [DIM, NQ]
_z = 1 - 2 * _bits                                                            # Z eigenvalues


def states(X, b, fmap, reps=2):
    """Return [N, 256] complex statevectors of the feature map for inputs X [N, 8]."""
    N = len(X)
    a = b * X
    if fmap == 'ry':
        psi = np.zeros((N,) + (2,) * NQ, np.complex128)
        psi[(slice(None),) + (0,) * NQ] = 1
        for _ in range(reps):
            for q in range(NQ):
                psi = _apply_1q(psi, _ry(a[:, q]), q)
            for q in range(NQ):
                psi = _cnot(psi, q, (q + 1) % NQ)
        return psi.reshape(N, DIM)
    if fmap == 'zz':
        # (U_phi H^n)^reps |0>, U_phi = exp(i [sum_i a_i Z_i + sum_ring a_i a_j Z_i Z_j]), a = b x
        ring = [(q, (q + 1) % NQ) for q in range(NQ)]
        ph = a @ _z.T                                                   # [N, DIM]
        for (i, j) in ring:
            ph = ph + (a[:, i] * a[:, j])[:, None] * (_z[:, i] * _z[:, j])[None, :]
        diag = np.exp(1j * ph)
        psi = np.full((N, DIM), 1 / np.sqrt(DIM), np.complex128)        # H^n |0>
        for r in range(reps):
            psi = psi * diag
            if r < reps - 1:
                psi = hadamard_all(psi)
        return psi
    raise ValueError(fmap)


def hadamard_all(psi):
    N = len(psi)
    p = psi.reshape((N,) + (2,) * NQ)
    H = np.array([[1, 1], [1, -1]], np.complex128) / np.sqrt(2)
    for q in range(NQ):
        p = _apply_1q(p, H, q)
    return p.reshape(N, DIM)


def qkernel(SA, SB, chunk=2048):
    """Fidelity kernel |<a|b>|^2, computed in row blocks so no full complex matrix is held."""
    K = np.empty((len(SA), len(SB)))
    SBT = SB.T
    for i in range(0, len(SA), chunk):
        K[i:i + chunk] = np.abs(SA[i:i + chunk].conj() @ SBT) ** 2
    return K


def rbf(A, B, gamma):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(d, 0))


def concentration(K):
    off = K[~np.eye(len(K), dtype=bool)]
    return {'offdiag_mean': float(off.mean()), 'offdiag_std': float(off.std())}


# ------------------------------------------------------------------ data
def load_features(name):
    picked = json.load(open(os.path.join(OUT_DIR, 'step1_subset_ranking.json')))['picked']
    classes = picked[name]
    cache = os.path.join(CKPT_DIR, f'feat_{name}.npz')
    if os.path.exists(cache):
        d = np.load(cache)
        return classes, [(d[f'F{s}'], d[f'y{s}']) for s in ('tr', 'va', 'te')]
    X, y = load_all()
    tr, va, te = split_indices(y)
    sd = torch.load(os.path.join(CKPT_DIR, 'cnn10_clean.pth'))
    bb = Backbone()
    bb.load_state_dict({k[len('backbone.'):]: v for k, v in sd.items() if k.startswith('backbone.')})
    out = []
    for idx in (tr, va, te):
        Xs, ys = subset(X, y, idx, classes)
        out.append((features(bb, Xs).numpy().astype(np.float64), ys.numpy()))
    np.savez(cache, Ftr=out[0][0], ytr=out[0][1], Fva=out[1][0], yva=out[1][1],
             Fte=out[2][0], yte=out[2][1])
    return classes, out


def stratified(y, n, seed):
    g = np.random.RandomState(seed)
    idx = []
    for c in np.unique(y):
        ids = np.where(y == c)[0]
        k = max(2, int(round(n * len(ids) / len(y))))
        idx += list(g.choice(ids, k, replace=False))
    return np.array(sorted(idx))


def reduce(Ftr, *others):
    """PCA to 8 dims + standardisation, fit on the given training features only."""
    pca = PCA(NQ, random_state=0).fit(Ftr)
    Ztr = pca.transform(Ftr)
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-8
    return [(Ztr - mu) / sd] + [(pca.transform(F) - mu) / sd for F in others]


# ------------------------------------------------------------------ tuning
def tune(Ztr, ytr, Zva, yva, log):
    """Grid search on val for both QSVM (fmap, b, C) and RBF SVM (gamma, C)."""
    rows = []
    for fmap in ('ry', 'zz'):
        for b in BANDWIDTHS:
            Str, Sva = states(Ztr, b, fmap), states(Zva, b, fmap)
            Ktr, Kva = qkernel(Str, Str), qkernel(Sva, Str)
            conc = concentration(Ktr)
            for C in CS:
                clf = SVC(C=C, kernel='precomputed').fit(Ktr, ytr)
                acc = float((clf.predict(Kva) == yva).mean())
                rows.append({'model': 'qsvm', 'fmap': fmap, 'bandwidth': b, 'C': C, 'val_acc': acc, **conc})
            log(f'    qsvm {fmap} b={b:<5} best val {max(r["val_acc"] for r in rows[-len(CS):]):.4f}'
                f'  offdiag {conc["offdiag_mean"]:.4f} ± {conc["offdiag_std"]:.4f}')
    for m in GAMMA_MULT:
        g = m / NQ
        Ktr, Kva = rbf(Ztr, Ztr, g), rbf(Zva, Ztr, g)
        conc = concentration(Ktr)
        for C in CS:
            clf = SVC(C=C, kernel='precomputed').fit(Ktr, ytr)
            acc = float((clf.predict(Kva) == yva).mean())
            rows.append({'model': 'rbf', 'gamma': g, 'C': C, 'val_acc': acc, **conc})
        log(f'    rbf gamma={g:<8.4f} best val {max(r["val_acc"] for r in rows[-len(CS):]):.4f}')
    best = {}
    for m in ('qsvm', 'rbf'):
        cand = [r for r in rows if r['model'] == m]
        best[m] = max(cand, key=lambda r: (r['val_acc'], -r['C']))   # ties -> smaller C
    return best, rows


def fit_eval(cfg, Ztr, ytr, Zev, yev):
    if cfg['model'] == 'qsvm':
        Str = states(Ztr, cfg['bandwidth'], cfg['fmap'])
        Ktr, Kev = qkernel(Str, Str), qkernel(states(Zev, cfg['bandwidth'], cfg['fmap']), Str)
    else:
        Ktr, Kev = rbf(Ztr, Ztr, cfg['gamma']), rbf(Zev, Ztr, cfg['gamma'])
    clf = SVC(C=cfg['C'], kernel='precomputed').fit(Ktr, ytr)
    return clf.predict(Kev), int(clf.n_support_.sum()), concentration(Ktr)


def mcnemar(pa, pb, y):
    """Exact McNemar test on paired test predictions."""
    a_only = int(((pa == y) & (pb != y)).sum())
    b_only = int(((pa != y) & (pb == y)).sum())
    n = a_only + b_only
    p = binomtest(a_only, n, 0.5).pvalue if n else 1.0
    return {'qsvm_right_rbf_wrong': a_only, 'rbf_right_qsvm_wrong': b_only, 'p_value': float(p)}


# ------------------------------------------------------------------ main
def main(name, lowdata):
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    classes, ((Ftr, ytr), (Fva, yva), (Fte, yte)) = load_features(name)
    log(f'{name} {classes}: train {len(ytr)}  val {len(yva)}  test {len(yte)}')

    # ---- full training set
    Ztr, Zva, Zte = reduce(Ftr, Fva, Fte)
    sub = np.arange(len(ytr))
    best, rows = tune(Ztr, ytr, Zva, yva, log)
    full = {}
    preds = {}
    for m in ('qsvm', 'rbf'):
        cfg = best[m]
        p, nsv, conc = fit_eval(cfg, Ztr, ytr, Zte, yte)
        acc = float((p == yte).mean())
        lo, hi = binomtest(int((p == yte).sum()), len(yte)).proportion_ci(0.95)
        preds[m] = p
        full[m] = {'config': cfg, 'test_acc': acc, 'test_ci95': [lo, hi], 'n_support': nsv,
                   'train_kernel': conc,
                   'confusion_matrix': confusion_matrix(yte, p).tolist(),
                   'report': classification_report(yte, p, target_names=classes, output_dict=True, digits=4)}
        log(f'  {m}: cfg={ {k: v for k, v in cfg.items() if k not in ("model",)} }  TEST {acc:.4f} '
            f'[{lo:.4f}, {hi:.4f}]  nSV {nsv}')
    full['mcnemar_qsvm_vs_rbf'] = mcnemar(preds['qsvm'], preds['rbf'], yte)
    log(f'  McNemar: {full["mcnemar_qsvm_vs_rbf"]}')

    # how much the 8-dim PCA bottleneck costs: RBF SVM on all 256 standardised features
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-8
    A, Bv, Bt = (Ftr - mu) / sd, (Fva - mu) / sd, (Fte - mu) / sd
    ref_best = None
    for mult in GAMMA_MULT:
        g = mult / A.shape[1]
        for C in CS:
            clf = SVC(C=C, kernel='precomputed').fit(rbf(A[sub], A[sub], g), ytr[sub])
            v = float((clf.predict(rbf(Bv, A[sub], g)) == yva).mean())
            if ref_best is None or v > ref_best[0]:
                ref_best = (v, g, C)
    clf = SVC(C=ref_best[2], kernel='precomputed').fit(rbf(A, A, ref_best[1]), ytr)
    ref_acc = float((clf.predict(rbf(Bt, A, ref_best[1])) == yte).mean())
    full['rbf_256d_reference'] = {'gamma': ref_best[1], 'C': ref_best[2], 'val_acc': ref_best[0], 'test_acc': ref_acc}
    log(f'  reference RBF SVM on all 256 features: TEST {ref_acc:.4f}')

    out = {'subset': name, 'classes': classes, 'n_train': int(len(ytr)), 'n_test': int(len(yte)),
           'full': full, 'sweep': rows}

    # ---- low-data
    if lowdata:
        low = []
        for frac in FRACS:
            for d in DRAWS:
                idx = stratified(ytr, int(round(frac * len(ytr))), seed=100 + d)
                Zt, Zv, Ze = reduce(Ftr[idx], Fva, Fte)
                b, _ = tune(Zt, ytr[idx], Zv, yva, lambda s: None)
                rec = {'frac': frac, 'draw': d, 'n_train': int(len(idx))}
                for m in ('qsvm', 'rbf'):
                    p, _, conc = fit_eval(b[m], Zt, ytr[idx], Ze, yte)
                    rec[m] = {'test_acc': float((p == yte).mean()), 'config': b[m], 'train_kernel': conc}
                low.append(rec)
                log(f'  low-data {frac:.2f} draw {d} (n={len(idx)}): qsvm {rec["qsvm"]["test_acc"]:.4f}  '
                    f'rbf {rec["rbf"]["test_acc"]:.4f}')
        out['lowdata'] = low
    out['runtime_s'] = time.time() - t0
    save_json(out, f'qsvm_{name}.json')
    log(f'done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main(sys.argv[1], '--lowdata' in sys.argv)
