"""Tables, tests and figure from results/final and results/long."""
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t, wilcoxon

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
NAMES = {'qucnet': 'QuCNet circuits', 'trig': 'Classical block, same size', 'noent': 'Circuits without entanglement',
         'tile': 'No circuits, features repeated', 'linear': 'No circuits, plain 64 features'}
PAPER = {'qucnet': 97.56, 'none': 96.78}
PRIMARY = [('qucnet', 'tile'), ('qucnet', 'trig')]


def load(folder):
    R = {}
    for f in glob.glob(os.path.join(RES, folder, '*.json')):
        d = json.load(open(f))
        R.setdefault(d['head'], {})[d['seed']] = d
    return R


def paired(R, a, b, key='acc'):
    return 100 * np.array([R[a][s][key] - R[b][s][key] for s in sorted(set(R.get(a, {})) & set(R.get(b, {})))])


def boot(d, n=20000):
    g = np.random.RandomState(0)
    return np.percentile(d[g.randint(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5])


def t_interval(d):
    return t.interval(.95, len(d) - 1, d.mean(), d.std(ddof=1) / len(d) ** .5)


def tables(R, title):
    md = [f'## {title}\n', '| Model | Weights | Seeds | Test accuracy, last epoch (%) | Best epoch picked on the test images (%) |', '|---|---|---|---|---|']
    for h in NAMES:
        if h in R:
            a, m = (100 * np.array([d[k] for d in R[h].values()]) for k in ('acc', 'max_acc'))
            sd = [f' ± {v.std(ddof=1):.2f}' if len(v) > 1 else '' for v in (a, m)]
            md.append(f"| {NAMES[h]} | {next(iter(R[h].values()))['n_weights']:,} | {len(a)} | {a.mean():.2f}{sd[0]} | {m.mean():.2f}{sd[1]} |")
    return md


def main():
    R, stats = load('final'), {}
    md = tables(R, 'Main runs')
    p = [wilcoxon(paired(R, *t)).pvalue for t in PRIMARY]
    lo, hi = np.argsort(p)
    holm = {PRIMARY[lo]: min(1, 2 * p[lo])}
    holm[PRIMARY[hi]] = max(holm[PRIMARY[lo]], p[hi])
    md += ['\n## Paired differences (points, last epoch)\n', '| Comparison | Seeds | Mean (95% CI) | Range over seeds | Seeds ahead | p |', '|---|---|---|---|---|---|']
    for a, b in PRIMARY + [('qucnet', 'noent'), ('qucnet', 'linear'), ('trig', 'tile')]:
        d = paired(R, a, b)
        if len(d) < 2:
            continue
        l, h = boot(d)
        pv = f'{holm[a, b]:.2g} (Holm)' if (a, b) in holm else f'{wilcoxon(d).pvalue:.2g}'
        md.append(f'| {NAMES[a]} minus {NAMES[b]} | {len(d)} | {d.mean():+.2f} ({l:+.2f}, {h:+.2f}) | {d.min():+.2f} to {d.max():+.2f} | {(d > 0).sum()}/{len(d)} | {pv} |')
        stats[f'{a}-{b}'] = dict(mean=d.mean(), ci=[l, h], ahead=int((d > 0).sum()), n=len(d), p=pv, values=d.tolist())
    L = load('long')
    if L:
        md += [''] + tables(L, '200 epochs')
        md += ['\n| Circuits minus none, 200 epochs | Seeds | Mean (95% t interval) | Range over seeds | Seeds ahead | Wilcoxon p |', '|---|---|---|---|---|---|']
        both = sorted(set(L['qucnet']) & set(L['tile']))
        for name, seeds in (('**Test: new seeds only** (2 to 9)', [s for s in both if s > 1]), ('All seeds (0 and 1 were known before the plan)', both)):
            d = 100 * np.array([L['qucnet'][s]['acc'] - L['tile'][s]['acc'] for s in seeds])
            if len(d) < 3:
                continue
            l, h = t_interval(d)
            p = wilcoxon(d).pvalue
            md.append(f'| {name} | {len(d)} | {d.mean():+.2f} ({l:+.2f}, {h:+.2f}) | {d.min():+.2f} to {d.max():+.2f} | {(d > 0).sum()}/{len(d)} | {p:.2g} |')
            stats['long new' if min(seeds) > 1 else 'long all'] = dict(mean=d.mean(), ci=[l, h], sd=d.std(ddof=1), ahead=int((d > 0).sum()), n=len(d), p=p, seeds=seeds, values=d.tolist())
    with open(os.path.join(RES, 'summary.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')
    with open(os.path.join(RES, 'stats.json'), 'w') as f:
        json.dump(stats, f, indent=1)
    print('\n'.join(md))
    figure(R)


def figure(R):
    order = [m for m in ('qucnet', 'trig', 'noent', 'tile', 'linear') if m in R]
    fig, ax = plt.subplots(figsize=(7.2, 3.4), constrained_layout=True)
    for i, m in enumerate(order[::-1]):
        a = 100 * np.array([d['acc'] for d in R[m].values()])
        ax.plot(a, np.full(len(a), i) + np.linspace(-.16, .16, len(a)), 'o', ms=5, color='#2a78d6' if m in ('qucnet', 'noent') else '#eb6834', alpha=.55, mew=0)
        ax.plot([a.mean()] * 2, [i - .3, i + .3], color='#0b0b0b', lw=2)
        ax.annotate(f'{a.mean():.2f}', (a.mean(), i + .32), ha='center', va='bottom', fontsize=9, color='#0b0b0b')
        ref = PAPER.get('none' if m == 'tile' else m)
        if ref:
            ax.plot(ref, i, 'D', ms=7, mfc='none', mec='#52514e', mew=1.5)
    ax.plot([], [], 'o', color='#2a78d6', label='Circuit'); ax.plot([], [], 'o', color='#eb6834', label='No circuit')
    ax.plot([], [], 'D', mfc='none', mec='#52514e', label='Reported in the paper')
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order[::-1]])
    ax.set_ylim(-.6, len(order) - .25)
    ax.set_xlabel('EuroSAT test accuracy (%)')
    ax.grid(axis='x', color='#e1e0d9', lw=.8); ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(length=0)
    ax.legend(loc='upper center', bbox_to_anchor=(.35, 1.18), ncol=3, frameon=False, fontsize=9)
    fig.savefig(os.path.join(RES, 'block_comparison.png'), dpi=200)


if __name__ == '__main__':
    main()
