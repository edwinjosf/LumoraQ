"""Collect step 1-3 results into results/summary.md and results/summary.png."""
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import OUT_DIR

SUBSETS = ['easy', 'median', 'hard']
MODELS = [('frozen', 'quantum', '8-qubit VQC head, frozen backbone'),
          ('frozen', 'classical8', 'classical 8-unit head, frozen backbone'),
          ('finetune', 'quantum', '8-qubit VQC head, fine-tuned end-to-end'),
          ('finetune', 'classical8', 'classical 8-unit head, fine-tuned end-to-end'),
          ('finetune', 'cnn', 'StrongCNN (Linear head), fine-tuned end-to-end')]

s1 = json.load(open(os.path.join(OUT_DIR, 'step1_cnn10.json')))
rank = json.load(open(os.path.join(OUT_DIR, 'step1_subset_ranking.json')))
lines = ['# 4-class results (held-out test, mean ± std over seeds)', '',
         f"10-class StrongCNN on the same clean split: test {s1['test_acc_10class']:.4f}", '']
for s in SUBSETS:
    lines.append(f"- **{s}**: {', '.join(rank['picked'][s])}")
lines += ['', '| model | ' + ' | '.join(SUBSETS) + ' |', '|---|' + '---|' * len(SUBSETS)]
table = {}
for mode, model, label in MODELS:
    row = [label]
    for s in SUBSETS:
        f = os.path.join(OUT_DIR, f'final_{s}_{mode}_{model}.json')
        if os.path.exists(f):
            d = json.load(open(f))
            table[(mode, model, s)] = (d['test_mean'], d['test_std'], len(d['runs']))
            row.append(f"{100 * d['test_mean']:.2f} ± {100 * d['test_std']:.2f} (n={len(d['runs'])})")
        else:
            row.append('n/a')
    lines.append('| ' + ' | '.join(row) + ' |')

lines += ['', '## Post-hoc (decided after seeing test results): median subset, VQC restricted to linear readout', '']
for mode in ['frozen', 'finetune']:
    f = os.path.join(OUT_DIR, f'final_median_{mode}_quantum_linear.json')
    if os.path.exists(f):
        d = json.load(open(f))
        c = d['config']
        lines.append(f"- {mode}: {100 * d['test_mean']:.2f} ± {100 * d['test_std']:.2f} (n={len(d['runs'])}), "
                     f"ansatz={c['ansatz']}, layers={c['layers']}, per-seed "
                     + ', '.join(f"{100 * r['test_acc']:.2f}" for r in d['runs']))
lines += ['', '## Best quantum configs (chosen on validation)', '']
for s in SUBSETS:
    f = os.path.join(OUT_DIR, f'step2_sweep_{s}.json')
    if os.path.exists(f):
        rows = [r for r in json.load(open(f))['rows'] if r['head'] == 'quantum']
        b = max(rows, key=lambda r: r['val_acc'])
        lines.append(f"- {s}: ansatz={b['ansatz']}, layers={b['layers']}, readout={b['readout']}, "
                     f"val={b['val_acc']:.4f} (worst of {len(rows)} configs: "
                     f"{min(r['val_acc'] for r in rows):.4f})")
open(os.path.join(OUT_DIR, 'summary.md'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))

fig, ax = plt.subplots(figsize=(9, 4.5))
w = 0.16
colors = ['#3b5bdb', '#868e96', '#1c7ed6', '#adb5bd', '#2b8a3e']
for i, (mode, model, label) in enumerate(MODELS):
    xs, ms, ss = [], [], []
    for j, s in enumerate(SUBSETS):
        if (mode, model, s) in table:
            m, sd, _ = table[(mode, model, s)]
            xs.append(j + (i - 2) * w); ms.append(100 * m); ss.append(100 * sd)
    ax.bar(xs, ms, w, yerr=[[max(0, min(sd, m - 85)) for sd, m in zip(ss, ms)], ss], label=label,
           color=colors[i], capsize=2)
    for x, m in zip(xs, ms):
        ax.text(x, max(m, 85) + 0.15 if m >= 85 else 85.3, f'{m:.1f}', ha='center',
                fontsize=6, rotation=90, va='bottom')
ax.set_xticks(range(3))
ax.set_xticklabels([f"{s}\n" + ', '.join(rank['picked'][s]) for s in SUBSETS], fontsize=7)
ax.set_ylabel('test accuracy (%)')
ax.set_ylim(85, 100.5)
ax.legend(fontsize=7, loc='lower left')
ax.set_title('EuroSAT 4-class subsets: 8-qubit hybrid vs classical baselines')
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, 'summary.png'), dpi=150)
