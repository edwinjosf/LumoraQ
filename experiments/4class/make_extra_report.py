"""Collect step 5/6 results into results/extra_summary.md."""
import json
import os
from collections import defaultdict

import numpy as np

from common import OUT_DIR


def load(name):
    f = os.path.join(OUT_DIR, name)
    return json.load(open(f)) if os.path.exists(f) else None


def ms(v):
    v = 100 * np.asarray(v)
    return f'{v.mean():.2f} ± {v.std():.2f} (n={len(v)})'


L = ['# Extra tests: where could a quantum model differ? (held-out test, mean ± std over seeds)', '']

g = load('extra_geodiff.json')
if g:
    L += ['## 1. Geometric difference (Huang et al. 2021)', '',
          'g(K_C || K_Q) for the chosen QSVM kernel vs the chosen RBF kernel and a linear kernel, on N '
          'stratified training images (kernels scaled to trace N). A quantum prediction advantage is only '
          'possible when g is of order sqrt(N).', '',
          '| subset | N | sqrt(N) | g(RBF‖Q), λ=0.001 / 0.01 / 0.1 | g(linear‖Q), λ=0.001 / 0.01 / 0.1 |', '|---|---|---|---|---|']
    for s, d in g.items():
        for N in sorted({r['N'] for r in d['rows']}):
            rr = sorted([r for r in d['rows'] if r['N'] == N], key=lambda r: r['lambda'])
            L.append(f"| {s} | {N} | {rr[0]['sqrtN']:.1f} | " + ' / '.join(f"{r['g_rbf']:.1f}" for r in rr)
                     + ' | ' + ' / '.join(f"{r['g_linear']:.1f}" for r in rr) + ' |')
    L.append('')

for sub in ('hard', 'median', 'easy'):
    p = load(f'extra_params_{sub}.json')
    if not p:
        continue
    L += [f'## 2. Parameter efficiency ({sub}; same 256→w projection + BN + tanh and w→4 readout; only the middle block differs)', '',
          '| width w | middle block | middle-block weights | total trainable | test accuracy |', '|---|---|---|---|---|']
    grp = defaultdict(list)
    for r in p['rows']:
        grp[(r['width'], r['kind'], r['layers'], r['middle_params'], r['total_params'])].append(r['test_acc'])
    for (w, k, Ly, mp, tp), v in grp.items():
        name = {'none': 'none (bottleneck only)', 'classical': 'classical Linear(w,w)+tanh'}.get(k, f'{w}-qubit VQC, {Ly} layer(s)')
        L.append(f'| {w} | {name} | {mp} | {tp} | {ms(v)} |')
    L.append('')

n = load('extra_noise_hard.json')
if n:
    L += ['## 3. Flipped training labels (hard; val/test labels clean)', '',
          '| flipped | VQC | classical 8-unit head | QSVM | RBF SVM |', '|---|---|---|---|---|']
    for rate in sorted({r['rate'] for r in n['rows']}):
        rr = [r for r in n['rows'] if r['rate'] == rate]
        L.append(f'| {int(100 * rate)}% | ' + ' | '.join(ms([r[m]['test_acc'] for r in rr]) for m in ('vqc', 'classical8', 'qsvm', 'rbf')) + ' |')
    nh = load('extra_noiseheads_hard.json')
    if nh:
        L += ['', 'Heads only, all seeds pooled (seeds 0-2 from the table above plus seeds 3-9):', '',
              '| flipped | VQC | classical 8-unit head | no middle block | VQC − classical, per seed (mean, wins/seeds) |', '|---|---|---|---|---|']
        for rate in (0.2, 0.4):
            a = [r for r in n['rows'] if r['rate'] == rate] + [r for r in nh['rows'] if r['rate'] == rate]
            v = np.array([r['vqc']['test_acc'] for r in a]); c = np.array([r['classical8']['test_acc'] for r in a])
            nn_ = [r['none8']['test_acc'] for r in a if 'none8' in r]
            d = v - c
            L.append(f'| {int(100 * rate)}% | {ms(v)} | {ms(c)} | {ms(nn_) if nn_ else ""} | '
                     f'{100 * d.mean():+.2f} pp, {int((d > 0).sum())}/{len(d)} |')
    L.append('')

t = load('extra_tenclass.json')
if t:
    L += ['## 4. All 10 classes', '', '| model | test accuracy |', '|---|---|']
    grp = defaultdict(list)
    for r in t['heads']:
        grp[r['kind']].append(r['test_acc'])
    names = {'classical8': 'classical 8-unit head', 'vqc_L4': '8-qubit VQC head (basic, 4 layers, linear readout)',
             'linear256': 'linear layer on all 256 features'}
    for k, v in grp.items():
        L.append(f'| {names.get(k, k)} | {ms(v)} |')
    if 'svm' in t:
        for m, lab in (('qsvm', '8-qubit QSVM (PCA-8)'), ('rbf', 'RBF SVM (PCA-8)')):
            L.append(f"| {lab} | {100 * t['svm'][m]['test_acc']:.2f} |")
        mc = t['svm']['mcnemar_qsvm_vs_rbf']
        L += ['', f"QSVM vs RBF SVM, exact McNemar on the same 4,050 test images: QSVM-only correct {mc['qsvm_right_rbf_wrong']}, "
              f"RBF-only correct {mc['rbf_right_qsvm_wrong']}, p = {mc['p_value']:.3f}. Validation preferred the RBF SVM "
              f"({100 * t['svm']['rbf']['config']['val_acc']:.2f} vs {100 * t['svm']['qsvm']['config']['val_acc']:.2f})."]
    L.append('')

for tag, desc in (('e30', '30 epochs, with BatchNorm after the 4-unit layer'),
                  ('e15_nobn', '15 epochs, no BatchNorm: unstable, shown for completeness')):
    sb = load(f'extra_sebastianelli_{tag}.json')
    if not sb:
        continue
    L += [f'## 5. Re-creation of the Sebastianelli et al. 2022 design ({desc}; trained from scratch, 10 classes)', '',
          '| middle block | trainable params | test accuracy |', '|---|---|---|']
    grp = defaultdict(list)
    pr = {}
    for r in sb['rows']:
        grp[r['middle']].append(r['test_acc']); pr[r['middle']] = r['trainable_params']
    names = {'q_realamp': '4-qubit RealAmplitudes-style circuit', 'classical16': 'classical 16-node layer (paper\'s "Classical v1")',
             'q_noent': '4-qubit circuit, no entanglement, no trainable gates', 'none': 'nothing (4 tanh units straight to output)'}
    for k, v in grp.items():
        L.append(f'| {names[k]} | {pr[k]} | {ms(v)} |')
    L.append('')

open(os.path.join(OUT_DIR, 'extra_summary.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
