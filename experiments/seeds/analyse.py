"""How often would three seeds have shown a gain for the circuit? Uses results/differences.json only, no training.

For every comparison, all ways to pick k of its seeds are formed and the mean difference of each pick is taken. A pick shows a "lead" if the
circuit is ahead on average, and a "publishable lead" if it is ahead by at least 0.5 points. That threshold is below every published gain tested
here (the smallest is 0.78). A comparison has a real gain if the circuit is ahead over all seeds with Wilcoxon p < 0.05; otherwise a
publishable lead is a false gain. Descriptive: written after the studies' results were known.

usage: python analyse.py     -> results/summary.md, results/stats.json, results/false_gains.png
"""
import itertools
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
BIG = .5
INK, MUTED, GRID, DARK, LIGHT = '#0b0b0b', '#52514e', '#e1e0d9', '#2a78d6', '#b7d3f6'


def picks(d, k):
    return d[np.array(list(itertools.combinations(range(len(d)), k)))].mean(1)


def boot(d, n=20000):
    g = np.random.RandomState(0)
    return np.percentile(d[g.randint(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5])


def measure(r):
    d = np.array(r['diff'])
    m = {'n': len(d), 'mean': d.mean(), 'sd': d.std(ddof=1), 'ci': boot(d).tolist(), 'p': float(wilcoxon(d).pvalue)}
    m['real_gain'] = bool(m['p'] < .05 and m['mean'] > 0)
    for k in (1, 3, 5):
        t = picks(d, k)
        m[f'k{k}'] = {'picks': len(t), 'lead': (t > 0).mean(), 'big': (t >= BIG).mean(), 'min': t.min(), 'max': t.max()}
        if r['reported_gain']:
            m[f'k{k}']['reported'] = (t >= r['reported_gain']).mean()
    q, c = (picks(np.array(r[k]), 3) for k in ('circuit', 'classical'))       # any three circuit runs against any three classical runs
    t = (q[:, None] - c[None, :]).ravel()
    m['unpaired'] = {'lead': (t > 0).mean(), 'big': (t >= BIG).mean(), 'max': t.max()}
    if r['reported_gain']:
        m['unpaired']['reported'] = (t >= r['reported_gain']).mean()
    ahead = int((d > 0).sum())
    m['three_of_three'] = ahead * (ahead - 1) * (ahead - 2) / (len(d) * (len(d) - 1) * (len(d) - 2))
    return m


def pct(x):
    return '0%' if x == 0 else '<1%' if x < .01 else f'{int(100 * x + .5)}%'


def figure(rows):
    rows = sorted(rows, key=lambda r: (r['real_gain'], -r['k3']['big'], -r['k3']['lead'], -r['mean']))
    y = np.array([i + (1. if r['real_gain'] else 0.) for i, r in enumerate(rows)])
    fig, ax = plt.subplots(figsize=(10, 7.4), constrained_layout=True)
    big, lead = (np.array([100 * r['k3'][k] for r in rows]) for k in ('big', 'lead'))
    ax.barh(y, big, .62, color=DARK, label=f'Ahead by {BIG} points or more')
    gap = np.where((big > 0) & (lead > big), .35, 0)
    ax.barh(y, np.maximum(lead - big - gap, 0), .62, left=big + gap, color=LIGHT, label=f'Ahead by less than {BIG}')
    for yi, r, b, l in zip(y, rows, big, lead):
        ax.text(l + 1.2, yi, pct(l / 100) + (f' ({pct(b / 100)})' if 0 < b < l else ''), va='center', fontsize=9, color=INK)
        ax.text(125, yi, f"{r['mean']:+.2f}", va='center', ha='right', fontsize=9, color=INK)
        ax.text(144, yi, f"{r['k3']['max']:+.2f}", va='center', ha='right', fontsize=9, color=INK)
    for x, t in ((125, 'All seeds'), (144, 'Best three')):
        ax.text(x, -1.05, t, ha='right', fontsize=9, color=MUTED)
    ax.text(144, -1.8, 'Circuit minus classical, points', ha='right', fontsize=9, color=MUTED)
    ax.set_yticks(y, [f"{r['study']}, against {r['control']}" for r in rows], fontsize=9, color=INK)
    ax.text(0, y[-1] - .85, 'For comparison, a real gain:', fontsize=9, color=MUTED, va='center')
    ax.set_xlim(0, 145); ax.set_ylim(y[-1] + .6, -2.2)
    ax.set_xticks(range(0, 101, 25), [f'{v}%' for v in range(0, 101, 25)])
    ax.set_xlabel('Share of all three-seed picks in which the circuit is ahead', x=50 / 145, fontsize=10)
    ax.vlines(range(25, 101, 25), -.6, y[-1] + .6, color=GRID, lw=.8, zorder=0)
    ax.spines[['top', 'right', 'bottom']].set_visible(False); ax.spines['left'].set_color('#b9b8b1'); ax.spines['left'].set_bounds(-.6, y[-1] + .6); ax.tick_params(length=0)
    ax.legend(loc='lower left', bbox_to_anchor=(-.01, .915), frameon=False, fontsize=9, ncols=2, handlelength=1.2, columnspacing=1.4)
    fig.savefig(os.path.join(RES, 'false_gains.png'), dpi=200)


def main():
    rows = [{**r, **measure(r)} for r in json.load(open(os.path.join(RES, 'differences.json')))]
    none = [r for r in rows if not r['real_gain']]
    L = ['# How often would three seeds have shown a gain?', '',
         f'{len(rows)} planned comparisons with at least 10 seeds. Circuit minus classical, points of test accuracy. "Lead" and "0.5 or more" are shares of all',
         'ways to pick three of the seeds.', '',
         '| Study | Circuit against | Seeds | All seeds (95% CI) | SD | Range over three-seed picks | Lead | 0.5 or more | Ahead in all three | Reported gain | Reached it |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        k = r['k3']
        L.append(f"| {r['study']} | {r['control']} | {r['n']} | {r['mean']:+.2f} ({r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}){' **real gain**' if r['real_gain'] else ''} | {r['sd']:.2f} | "
                 f"{k['min']:+.2f} to {k['max']:+.2f} | {pct(k['lead'])} | {pct(k['big'])} | {pct(r['three_of_three'])} | "
                 + (f"{r['reported_gain']:.2f} | {pct(k['reported'])} |" if r['reported_gain'] else '- | - |'))
    L += ['', f'## The {len(none)} comparisons without a real gain, by number of seeds', '',
          '| Seeds | Average share with a lead | Average share with 0.5 or more | Comparisons where a lead of 0.5 is possible |', '|---|---|---|---|']
    total = {}
    for k in (1, 3, 5):
        a = [r[f'k{k}'] for r in none]
        total[k] = {'lead': np.mean([x['lead'] for x in a]), 'big': np.mean([x['big'] for x in a]), 'possible': sum(x['big'] > 0 for x in a),
                    'any_lead': sum(x['lead'] > 0 for x in a)}
        L.append(f"| {k} | {pct(total[k]['lead'])} | {pct(total[k]['big'])} | {total[k]['possible']} of {len(none)} |")
    u = [r['unpaired'] for r in none]
    total['unpaired'] = {'lead': np.mean([x['lead'] for x in u]), 'big': np.mean([x['big'] for x in u]), 'possible': sum(x['big'] > 0 for x in u)}
    L.append(f"| 3, not paired | {pct(total['unpaired']['lead'])} | {pct(total['unpaired']['big'])} | {total['unpaired']['possible']} of {len(none)} |")
    L += ['', '"Not paired": any three circuit runs against any three classical runs, as when a paper does not match its seeds.', '',
          '## Reaching the reported gain', '', '| Study | Circuit against | Reported gain | One seed | Three seeds | Three seeds, not paired |', '|---|---|---|---|---|---|']
    L += [f"| {r['study']} | {r['control']} | {r['reported_gain']:.2f} | {pct(r['k1']['reported'])} | {pct(r['k3']['reported'])} | {pct(r['unpaired']['reported'])} |"
          for r in rows if r['reported_gain']]
    with open(os.path.join(RES, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    keep = ('study', 'control', 'reported_gain', 'n', 'mean', 'sd', 'ci', 'p', 'real_gain', 'k1', 'k3', 'k5', 'unpaired', 'three_of_three')
    with open(os.path.join(RES, 'stats.json'), 'w') as f:
        json.dump({'comparisons': [{k: r[k] for k in keep} for r in rows], 'without_real_gain': total}, f, indent=1, default=float)
    print('\n'.join(L))
    figure(rows)


if __name__ == '__main__':
    main()
