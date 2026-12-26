"""Tables, tests and figure from results/final."""
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
NAMES = {'qmc': 'QMC-Net circuits', 'dense': 'Classical block, same size', 'noent': 'Circuits without entanglement',
         'cos': 'Cosine, no weights', 'none': "Nothing (paper's ablation)", 'realamp': 'One generic circuit for all bands',
         'cnn': 'Small CNN (separate model)', 'qmc+res': 'QMC-Net circuits + residual',
         'dense+res': 'Classical block + residual', 'qmc-small': 'QMC-Net circuits, small initial angles (exploratory)'}
PAPER = {'qmc': 93.80, 'none': 84.54, 'realamp': 92.04, 'qmc+res': 94.69}


def load():
    R = {}
    for f in glob.glob(os.path.join(RES, 'final', '*.json')) + glob.glob(os.path.join(RES, 'exploratory', '*.json')):
        d = json.load(open(f))
        R.setdefault(d['model'], {})[d['seed']] = d
    return R


def paired(R, a, b, key='test_acc_last'):
    seeds = sorted(set(R.get(a, {})) & set(R.get(b, {})))
    return 100 * np.array([R[a][s][key] - R[b][s][key] for s in seeds])


def boot(d, n=20000):
    g = np.random.RandomState(0)
    return np.percentile(d[g.randint(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5])


def main():
    R, md, stats = load(), [], {}
    md += ['## Test accuracy (%)\n', '| Encoder block | Weights | Seeds | Last epoch | Best validation epoch | Paper |', '|---|---|---|---|---|---|']
    for m in NAMES:
        if m not in R:
            continue
        a = [100 * np.array([d[k] for d in R[m].values()]) for k in ('test_acc_last', 'test_acc_best')]
        c = [f'{x.mean():.2f} ± {x.std(ddof=1):.2f}' if len(x) > 1 else f'{x[0]:.2f}' for x in a]
        n = next(iter(R[m].values()))['n_weights']
        md.append(f"| {NAMES[m]} | {n:,} | {len(a[0])} | {c[0]} | {c[1]} | {PAPER.get(m, '')} |")
        stats[m] = {'mean': a[0].mean(), 'sd': a[0].std(ddof=1) if len(a[0]) > 1 else None, 'n': len(a[0]), 'best': a[1].mean()}

    prim = [('qmc', 'none'), ('qmc', 'dense')]
    p = [wilcoxon(paired(R, *t)).pvalue for t in prim]
    lo, hi = np.argsort(p)
    holm = {prim[lo]: min(1, 2 * p[lo])}
    holm[prim[hi]] = max(holm[prim[lo]], p[hi])
    md += ['\n## Paired differences (points)\n', '| Comparison | Seeds | Last epoch (95% CI) | Seeds ahead | p | Best validation epoch |', '|---|---|---|---|---|---|']
    for a, b in prim + [('qmc', 'noent'), ('qmc', 'cos'), ('qmc', 'cnn'), ('qmc', 'realamp'), ('dense', 'none'),
                        ('qmc+res', 'dense+res'), ('qmc+res', 'qmc'), ('qmc-small', 'qmc'),
                        ('qmc-small', 'dense'), ('qmc-small', 'noent')]:
        d = paired(R, a, b)
        if len(d) < 2:
            continue
        l, h = boot(d)
        e = paired(R, a, b, 'test_acc_best')
        pv = f'{holm[a, b]:.2g} (Holm)' if (a, b) in holm else f'{wilcoxon(d).pvalue:.2g}'
        md.append(f'| {NAMES[a]} minus {NAMES[b]} | {len(d)} | {d.mean():+.2f} ({l:+.2f}, {h:+.2f}) | {(d > 0).sum()}/{len(d)} | {pv} | {e.mean():+.2f} |')
        stats[f'{a}-{b}'] = {'mean': d.mean(), 'ci': [l, h], 'ahead': int((d > 0).sum()), 'n': len(d), 'p': pv, 'best': e.mean()}

    with open(os.path.join(RES, 'summary.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    with open(os.path.join(RES, 'stats.json'), 'w') as f:
        json.dump(stats, f, indent=1)
    print('\n'.join(md))
    figure(R)


def figure(R):
    order = [m for m in ('qmc', 'dense', 'noent', 'cos', 'none') if m in R]
    fig, ax = plt.subplots(figsize=(7.2, 3.2), constrained_layout=True)
    for i, m in enumerate(order[::-1]):
        a = 100 * np.array([d['test_acc_last'] for d in R[m].values()])
        col = '#2a78d6' if m in ('qmc', 'noent') else '#eb6834'
        ax.plot(a, np.full(len(a), i) + np.linspace(-.16, .16, len(a)), 'o', ms=5, color=col, alpha=.55, mew=0)
        ax.plot([a.mean()] * 2, [i - .3, i + .3], color='#0b0b0b', lw=2)
        ax.annotate(f'{a.mean():.1f}', (a.mean(), i + .32), ha='center', va='bottom', fontsize=9, color='#0b0b0b')
        if m in PAPER:
            ax.plot(PAPER[m], i, 'D', ms=7, mfc='none', mec='#52514e', mew=1.5)
    ax.plot([], [], 'o', color='#2a78d6', label='Circuit'); ax.plot([], [], 'o', color='#eb6834', label='No circuit')
    ax.plot([], [], 'D', mfc='none', mec='#52514e', label='Reported in the paper')
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order[::-1]])
    ax.set_ylim(-.6, len(order) - .25)
    ax.set_xlabel('EuroSAT test accuracy (%)')
    ax.grid(axis='x', color='#e1e0d9', lw=.8); ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(length=0)
    ax.legend(loc='upper center', bbox_to_anchor=(.35, 1.16), ncol=3, frameon=False, fontsize=9)
    fig.savefig(os.path.join(RES, 'encoder_comparison.png'), dpi=200)


if __name__ == '__main__':
    main()
