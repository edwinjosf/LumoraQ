"""Collect step 7 (raw-pixel) results into results/rawpixels_summary.md."""
import json
import os

import numpy as np
from scipy.stats import ttest_rel

from common import OUT_DIR


def load(n):
    f = os.path.join(OUT_DIR, n)
    return json.load(open(f))['rows'] if os.path.exists(f) else []


vqc = [r for r in load('extra_rawpixels_L3_e100.json') + load('extra_rawpixels_L3_e100_s34.json') if r['kind'] == 'vqc']
vqc25 = [r for r in load('extra_rawpixels_L3.json') if r['kind'] == 'vqc']
cls = load('extra_rawpixels_classical.json') + load('extra_rawpixels_classical_s34.json')
harm = load('extra_rawpixels_harmonics.json')

groups = [('8-qubit VQC, 3 re-uploading layers, 100 epochs, lr {3e-2, 1e-1}', vqc),
          ('8-qubit VQC, same, 25 epochs, lr {1e-2, 3e-2}', vqc25)]
names = {'mlp_tanh': 'MLP 16-6-4, tanh', 'mlp_relu': 'MLP 16-6-4, ReLU',
         'fourier': 'cos/sin(s x) features (frequency 1) -> 3 tanh -> 4',
         'harm_h1': 'cos/sin(k s x), k = 1..3 -> 1 tanh -> 4', 'harm_h3': 'cos/sin(k s x), k = 1..3 -> 3 tanh -> 4',
         'harm_lin': 'cos/sin(k s x), k = 1..3 -> linear 4'}
for k in names:
    rr = [r for r in cls + harm if r['kind'] == k]
    if rr:
        groups.append((names[k], rr))

L = ['# Raw pixels, no CNN: 8-qubit VQC vs classical models (hard subset, held-out test)', '',
     'Input: greyscale, 4x4 average-pooled (16 numbers), standardised. Classical models are tuned over '
     'lr {1e-2, 3e-2, 1e-1, 3e-1} x epochs {25, 100, 300} on validation; the VQC over the smaller grid shown.', '',
     '| model | weights | seeds | test accuracy (mean ± std) | per seed |', '|---|---|---|---|---|']
for name, rr in groups:
    rr = sorted(rr, key=lambda r: r['seed'])
    a = np.array([r['test_acc'] for r in rr]) * 100
    L.append(f"| {name} | {rr[0]['params']} | {len(rr)} | {a.mean():.2f} ± {a.std():.2f} | "
             + ', '.join(f'{v:.1f}' for v in a) + ' |')

best = {r['seed']: r['test_acc'] for r in cls if r['kind'] == 'fourier'}
pv = {r['seed']: r['test_acc'] for r in vqc}
common = sorted(set(best) & set(pv))
if len(common) >= 2:
    d = np.array([pv[s] - best[s] for s in common]) * 100
    t = ttest_rel([pv[s] for s in common], [best[s] for s in common])
    L += ['', f'VQC (100 epochs) minus best weight-matched classical model (frequency-1 cos/sin), same seeds '
          f'{common}: ' + ', '.join(f'{v:+.2f}' for v in d) + f' pp; mean {d.mean():+.2f} pp, '
          f'VQC ahead on {int((d > 0).sum())}/{len(d)} seeds, paired t-test p = {t.pvalue:.3f}.']
L += ['', 'Chance is 25 %. A CNN on full images gets about 95 % on this subset, so this is a deliberately '
      'starved, low-capacity regime.']
open(os.path.join(OUT_DIR, 'rawpixels_summary.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
