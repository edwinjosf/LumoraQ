"""Tables, tests and figure of the plan -> results/summary.md, stats.json, accuracy.png"""
import json
import os
import statistics as st
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from run import PAPER, RES, SEEDS, SHARES, best_settings

OUT = sys.argv[1] if len(sys.argv) > 1 else RES
NAMES = {'quantum': 'Their circuit', 'no_entangling': 'Circuit without trained entangling gates', 'untrained': 'Circuit with random, fixed angles',
         'narrow': 'Their classical network (narrow)', 'separable': 'Same size, one kernel per channel', 'factorised': 'Same size, rows and columns',
         'wide': 'Wider classical network, 925 weights', 'nothing': 'Nothing, plain average', 'cosine': 'Fixed cosine and sine'}
SIZE = {1.0: '3,000', .1: '300'}
THEIRS = {('quantum', 1.0): '95.4 ± 0.3', ('narrow', 1.0): '91.7 ± 2.4', ('quantum', .1): '87.0 ± 1.1', ('narrow', .1): '74.9 ± 2.1'}
runs = json.load(open(os.path.join(OUT, 'final.json')))
best = best_settings()


def pick(block, share, cfg=None, col='test_acc'):
    cfg = cfg or best[block, share]
    v = {r['seed']: r[col] for r in runs if (r['block'], r['share'], r['lr'], r['alpha']) == (block, share, cfg['lr'], cfg['alpha'])}
    assert sorted(v) == list(SEEDS), (block, share, sorted(v))
    return np.array([v[s] for s in SEEDS]) * (100 if col.endswith('acc') else 1)


def same_size():
    """The plan's rule: higher validation accuracy with its best settings, averaged over both training sizes"""
    tuning = json.load(open(os.path.join(RES, 'tuning.json')))
    def score(b):
        return st.mean(st.mean(r['val_acc'] for r in tuning if (r['block'], r['share']) == (b, s) and {k: r[k] for k in ('lr', 'alpha')} == best[b, s]) for s in SHARES)
    return max(('separable', 'factorised'), key=score)


def compare(a, b):
    d = a - b
    boot = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
    return {'mean': d.mean(), 'lo': np.percentile(boot, 2.5), 'hi': np.percentile(boot, 97.5), 'ahead': int((d > 1e-9).sum()),
            'p': float(wilcoxon(d.round(6)).pvalue) if np.any(np.abs(d) > 1e-9) else 1.}


def holm(ps):
    out, worst = [0.] * len(ps), 0.
    for i, j in enumerate(np.argsort(ps)):
        worst = max(worst, min(1., ps[j] * (len(ps) - i)))
        out[j] = worst
    return out


def cell(v):
    return f'{v.mean():.2f} ± {v.std(ddof=1):.2f}'


def row(t, p):
    return f"{t['mean']:+.2f} ({t['lo']:+.2f}, {t['hi']:+.2f}) | {t['ahead']} of {len(SEEDS)} | {p:.2g}"


def figure(fair):
    order = ['quantum', 'no_entangling', 'untrained', 'cosine', 'nothing', 'wide', 'separable', 'factorised', 'narrow']
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True, constrained_layout=True)
    for ax, s in zip(axes, SHARES):
        for i, b in enumerate(order):
            v, y = pick(b, s), len(order) - 1 - i
            color = '#2a78d6' if b in ('quantum', 'no_entangling', 'untrained') else '#eb6834'
            ax.plot(v, np.full(len(v), y) + np.linspace(-.18, .18, len(v)), 'o', ms=4, color=color, alpha=.35, mew=0)
            ax.plot([v.mean()] * 2, [y - .32, y + .32], color=color, lw=2.4, solid_capstyle='round')
            ax.annotate(f'{v.mean():.1f}', (1.01, y), xycoords=('axes fraction', 'data'), va='center', fontsize=9, color='#191919')
        ax.set(title=f'{SIZE[s]} training images', xlabel='Test accuracy (%)', yticks=range(len(order)), yticklabels=[NAMES[b] for b in order[::-1]])
        ax.grid(axis='x', color='#e1e0d9', lw=.8); ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(length=0)
    fig.legend(handles=[plt.Line2D([], [], color=c, marker='o', ls='', label=l) for c, l in (('#2a78d6', 'Circuit'), ('#eb6834', 'No circuit'))],
               loc='outside lower center', ncols=2, frameon=False, fontsize=9)
    fig.savefig(os.path.join(OUT, 'accuracy.png'), dpi=200)


def lower_rate():
    """Added after the results: validation accuracy at a learning rate below the grid, same alpha and seeds"""
    rows = {n: json.load(open(os.path.join(RES, n))) for n in ('tuning.json', 'lower_lr.json')}
    def val(n, b, s, lr):
        v = [100 * r['val_acc'] for r in rows[n] if (r['block'], r['share'], r['lr'], r['alpha']) == (b, s, lr, best[b, s]['alpha'])]
        assert len(v) == 3, (n, b, s, lr)
        return st.mean(v)
    L = ['', '## A learning rate below the grid (added after the results)\n', 'Mean validation accuracy over seeds 900-902, same alpha. No test image was used.\n',
         '| Block | Training images | Chosen rate | Accuracy | With 0.001 | Change |', '|---|---|---|---|---|---|']
    for b in ('quantum', 'cosine', 'narrow', 'separable', 'factorised', 'wide'):
        for s in SHARES:
            old, new = val('tuning.json', b, s, best[b, s]['lr']), val('lower_lr.json', b, s, .001)
            L.append(f"| `{b}` | {SIZE[s]} | {best[b, s]['lr']} | {old:.2f} | {new:.2f} | {new - old:+.2f} |")
    return L


def main():
    fair = same_size()
    tests = [('quantum', 'narrow', 1.0), ('quantum', 'narrow', .1), ('quantum', fair, 1.0), ('quantum', fair, .1)]
    res = [compare(pick(a, s), pick(b, s)) for a, b, s in tests]
    ps = holm([t['p'] for t in res])
    L = [f'# MLTQNN on EuroSAT: results\n\n{len(SEEDS)} seeds. Test accuracy in %, mean and standard deviation. The same-size block chosen on validation images is `{fair}`.\n',
         '## Primary tests\n', '| | Test | Training images | Difference in points (95% CI) | Seeds ahead | Holm-corrected p |', '|---|---|---|---|---|---|']
    L += [f'| {i} | `{a}` minus `{b}` | {SIZE[s]} | {row(t, p)} |' for i, ((a, b, s), t, p) in enumerate(zip(tests, res, ps), 1)]
    L += ['', '## Every block, with its own tuned settings\n', '| Block | Weights | 3,000 images | 300 images | In the paper |', '|---|---|---|---|---|']
    for b in NAMES:
        w = next(r['block_weights'] for r in runs if r['block'] == b)
        paper = ' and '.join(THEIRS[b, s] for s in SHARES) if (b, 1.0) in THEIRS else ''
        L.append(f'| `{b}`: {NAMES[b]} | {w} | {cell(pick(b, 1.0))} | {cell(pick(b, .1))} | {paper} |')
    L += ['', "## `quantum` minus each other block (secondary, uncorrected p)\n", '| Block | Training images | Difference in points (95% CI) | Seeds ahead | p |', '|---|---|---|---|---|']
    second = {}
    for b in list(NAMES)[1:]:
        for s in SHARES:
            t = second[f'{b}_{SIZE[s]}'] = compare(pick('quantum', s), pick(b, s))
            L.append(f"| `{b}` | {SIZE[s]} | {row(t, t['p'])} |")
    L += ['', "## With the paper's own settings (learning rate 0.01, alpha 5)\n", '| Training images | `quantum` | `narrow` | Difference in points (95% CI) | Seeds ahead | p |', '|---|---|---|---|---|---|']
    own = {}
    for s in SHARES:
        q, n = pick('quantum', s, PAPER), pick('narrow', s, PAPER)
        t = own[SIZE[s]] = compare(q, n)
        L.append(f"| {SIZE[s]} | {cell(q)} | {cell(n)} | {row(t, t['p'])} |")
    L += ['', '## Runs that end far below the others\n', 'Runs more than 5 points below the median of their block.\n', '| Block | 3,000 images | 300 images |', '|---|---|---|']
    low = lambda v: f'{(v < np.median(v) - 5).sum()} (lowest {v.min():.1f})'
    L += [f'| `{b}` | {low(pick(b, 1.0))} | {low(pick(b, .1))} |' for b in NAMES]
    L += [f"| `{b}`, the paper's settings | {low(pick(b, 1.0, PAPER))} | {low(pick(b, .1, PAPER))} |" for b in ('quantum', 'narrow')]
    L += ['', '## Settings chosen on validation images\n', '| Block | 3,000 images | 300 images |', '|---|---|---|']
    L += [f'| `{b}` | ' + ' | '.join(f"learning rate {best[b, s]['lr']}, alpha {best[b, s]['alpha']}" for s in SHARES) + ' |' for b in NAMES]
    if os.path.exists(os.path.join(RES, 'lower_lr.json')):
        L += lower_rate()
    with open(os.path.join(OUT, 'summary.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    json.dump({'same_size_block': fair, 'primary': [{'test': f'{a} - {b}, {SIZE[s]}', **t, 'p_holm': p} for (a, b, s), t, p in zip(tests, res, ps)],
               'secondary': second, 'paper_settings': own}, open(os.path.join(OUT, 'stats.json'), 'w'), indent=1)
    figure(fair)


if __name__ == '__main__':
    main()
