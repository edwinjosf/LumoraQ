"""Collect step 4 (QSVM vs RBF SVM) results into results/qsvm_summary.md and results/qsvm_lowdata.png."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import OUT_DIR

SUBSETS = ['easy', 'median', 'hard']
COL = {'qsvm': '#257de0', 'rbf': '#f47230'}
LABEL = {'qsvm': '8-qubit QSVM', 'rbf': 'classical RBF SVM'}

res = {s: json.load(open(os.path.join(OUT_DIR, f'qsvm_{s}.json')))
       for s in SUBSETS if os.path.exists(os.path.join(OUT_DIR, f'qsvm_{s}.json'))}
prev = {}
for s in SUBSETS:
    for mode, model in [('frozen', 'quantum'), ('frozen', 'classical8')]:
        f = os.path.join(OUT_DIR, f'final_{s}_{mode}_{model}.json')
        if os.path.exists(f):
            d = json.load(open(f))
            prev[(model, s)] = (d['test_mean'], d['test_std'])
f = os.path.join(OUT_DIR, 'final_median_frozen_quantum_linear.json')
if os.path.exists(f):
    d = json.load(open(f))
    prev[('quantum_linear', 'median')] = (d['test_mean'], d['test_std'])


def pct(x):
    return f'{100 * x:.2f}'


L = ['# QSVM vs classical RBF SVM (held-out test)', '',
     'Same clean split, subsets and frozen backbone as the VQC runs. Features: backbone (256-d) '
     '-> PCA to 8 dims fit on train -> standardised. Hyper-parameters chosen on validation.', '',
     '## Full training set', '',
     '| model | ' + ' | '.join(res) + ' |', '|---|' + '---|' * len(res)]
for m in ('qsvm', 'rbf'):
    row = [LABEL[m] + ' (PCA-8 features)']
    for s in res:
        r = res[s]['full'][m]
        row.append(f"{pct(r['test_acc'])} [{pct(r['test_ci95'][0])}, {pct(r['test_ci95'][1])}]")
    L.append('| ' + ' | '.join(row) + ' |')
row = ['RBF SVM on all 256 features (reference)']
for s in res:
    row.append(pct(res[s]['full']['rbf_256d_reference']['test_acc']))
L.append('| ' + ' | '.join(row) + ' |')
for key, lab in [('quantum', '8-qubit VQC head (earlier run, 5 seeds)'),
                 ('classical8', 'classical 8-unit head (earlier run, 5 seeds)')]:
    row = [lab]
    for s in res:
        v = prev.get((key, s))
        row.append(f'{pct(v[0])} ± {pct(v[1])}' if v else '')
    L.append('| ' + ' | '.join(row) + ' |')
L += ['', 'SVM results are deterministic for a given training set; brackets are 95 % '
      'Clopper-Pearson intervals over test images. The earlier VQC/classical heads learn their own '
      '256->8 projection and train on augmented views, so they are context, not a matched comparison.', '']
L += ['Paired test (exact McNemar, same test images):', '']
for s in res:
    mc = res[s]['full']['mcnemar_qsvm_vs_rbf']
    L.append(f"- {s}: QSVM right & RBF wrong {mc['qsvm_right_rbf_wrong']}, RBF right & QSVM wrong "
             f"{mc['rbf_right_qsvm_wrong']}, p = {mc['p_value']:.3g}")
L += ['', 'Chosen settings and kernel concentration (off-diagonal train-kernel values, mean ± std):', '']
for s in res:
    q, r = res[s]['full']['qsvm'], res[s]['full']['rbf']
    qc, rc = q['config'], r['config']
    L.append(f"- {s}: QSVM map={qc['fmap']} bandwidth={qc['bandwidth']} C={qc['C']} "
             f"(val {pct(qc['val_acc'])}), off-diag {q['train_kernel']['offdiag_mean']:.3f} ± "
             f"{q['train_kernel']['offdiag_std']:.3f}; RBF gamma={rc['gamma']:.4g} C={rc['C']} "
             f"(val {pct(rc['val_acc'])}), off-diag {r['train_kernel']['offdiag_mean']:.3f} ± "
             f"{r['train_kernel']['offdiag_std']:.3f}")
L += ['', 'Concentration across the bandwidth grid (QSVM, from the validation sweep):', '',
      '| subset | map | ' + ' | '.join(f'b={b}' for b in sorted({r['bandwidth'] for s in res for r in res[s]['sweep'] if r['model'] == 'qsvm'})) + ' |']
bws = sorted({r['bandwidth'] for s in res for r in res[s]['sweep'] if r['model'] == 'qsvm'})
L.append('|---|---|' + '---|' * len(bws))
for s in res:
    for fmap in ('ry', 'zz'):
        cells = []
        for b in bws:
            rows = [r for r in res[s]['sweep'] if r['model'] == 'qsvm' and r['fmap'] == fmap and r['bandwidth'] == b]
            best = max(r['val_acc'] for r in rows)
            cells.append(f"val {pct(best)}, std {rows[0]['offdiag_std']:.3f}")
        L.append(f'| {s} | {fmap} | ' + ' | '.join(cells) + ' |')

low = {s: res[s]['lowdata'] for s in res if 'lowdata' in res[s]}
if low:
    L += ['', '## Low-data (fraction of the training set, 5 random stratified draws each)', '',
          '| subset | train fraction | n train | QSVM | RBF SVM | QSVM - RBF (per draw) |', '|---|---|---|---|---|---|']
    for s in low:
        for frac in sorted({r['frac'] for r in low[s]}):
            rr = [r for r in low[s] if r['frac'] == frac]
            q = np.array([r['qsvm']['test_acc'] for r in rr])
            c = np.array([r['rbf']['test_acc'] for r in rr])
            d = q - c
            L.append(f"| {s} | {int(100 * frac)}% | {rr[0]['n_train']} | {pct(q.mean())} ± {pct(q.std())} | "
                     f"{pct(c.mean())} ± {pct(c.std())} | {100 * d.mean():+.2f} (min {100 * d.min():+.2f}, "
                     f"max {100 * d.max():+.2f}) |")

    fig, axes = plt.subplots(1, len(low), figsize=(4.2 * len(low), 3.6), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, low):
        fr = sorted({r['frac'] for r in low[s]})
        for m in ('qsvm', 'rbf'):
            mean, lo, hi = [], [], []
            for f_ in fr:
                v = np.array([r[m]['test_acc'] for r in low[s] if r['frac'] == f_]) * 100
                mean.append(v.mean()); lo.append(v.min()); hi.append(v.max())
            full = res[s]['full'][m]['test_acc'] * 100
            xs = [100 * f_ for f_ in fr] + [100]
            ys = mean + [full]
            off = 0.97 if m == 'qsvm' else 1.03
            ax.errorbar([x * off for x in xs[:-1]], mean, yerr=[np.array(mean) - lo, np.array(hi) - mean],
                        fmt='none', ecolor=COL[m], elinewidth=1.5, capsize=0)
            ax.plot([x * off for x in xs], ys, color=COL[m], lw=2, marker='o', ms=5, label=LABEL[m])
        ax.set_xscale('log')
        ax.set_xticks([1, 5, 10, 25, 100]); ax.set_xticklabels(['1%', '5%', '10%', '25%', '100%'])
        ax.set_title(f"{s}: {', '.join(res[s]['classes'])}", fontsize=8.5, color='#191919')
        ax.set_xlabel('share of training set used', fontsize=9, color='#666666')
        ax.grid(axis='y', color='#e6e6e6', lw=0.8)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors='#666666', labelsize=8)
    axes[0].set_ylabel('test accuracy (%)', fontsize=9, color='#666666')
    axes[0].legend(frameon=False, fontsize=8, loc='lower right')
    fig.suptitle('QSVM vs classical RBF SVM on the same 8 features (dot = mean, bar = range over 5 draws)',
                 fontsize=10, color='#191919')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, 'qsvm_lowdata.png'), dpi=150)

open(os.path.join(OUT_DIR, 'qsvm_summary.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
