"""Tables, tests and figure from results/tuning.json and results/final.json."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
WIDTHS = (4, 8, 16)
NAMES = {'cz': 'Circuit, CZ ring', 'cnot': 'Circuit, CNOT ring', 'noent': 'Circuit without entanglement',
         'matched': 'Classical block, same size', 'dense': 'Classical dense layer', 'none': 'No middle block',
         'linear': 'Linear layer on all 256 features'}
PRIMARY = [(('cz', 16), ('cz', 8)), (('cz', 16), ('matched', 16)), (('cz', 16), ('none', 16))]
SECONDARY = [(('cz', 16), ('cnot', 16)), (('cz', 16), ('noent', 16)), (('cz', 16), ('dense', 16)), (('cz', 16), ('linear', 256)),
             (('cz', 8), ('cz', 4)), (('cnot', 8), ('cnot', 4)), (('cnot', 16), ('cnot', 8)),
             (('none', 8), ('none', 4)), (('none', 16), ('none', 8)),
             (('cz', 8), ('none', 8)), (('cz', 8), ('matched', 8)), (('cz', 4), ('none', 4)), (('cz', 4), ('matched', 4))]


def load(name):
    return json.load(open(os.path.join(RES, name)))


def boot(d, n=20000):
    g = np.random.RandomState(0)
    return np.percentile(d[g.randint(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5])


def holm(p):
    out, worst = [0.] * len(p), 0.
    for rank, i in enumerate(np.argsort(p)):
        worst = max(worst, min(1., (len(p) - rank) * p[i]))
        out[i] = worst
    return out


def label(m):
    return NAMES[m[0]] + ('' if m[0] == 'linear' else f', {m[1]}')


def main():
    runs, tuning = load('final.json'), load('tuning.json')
    acc = {}
    for r in runs:
        acc.setdefault((r['block'], r['width']), {})[r['seed']] = 100 * r['test_acc']
    acc = {m: np.array([a[s] for s in sorted(a)]) for m, a in acc.items()}
    weights = {(r['block'], r['width']): r['middle_weights'] for r in runs}
    cfg = {(r['block'], r['width']): r for r in runs}

    md = ['## Test accuracy (%), mean ± standard deviation over 10 seeds\n',
          '| Middle block | Weights in the block | 4 wide | 8 wide | 16 wide |', '|---|---|---|---|---|']
    for b in list(NAMES)[:-1]:
        md.append(f"| {NAMES[b]} | {' / '.join(str(weights[b, w]) for w in WIDTHS)} | "
                  + ' | '.join(f'{acc[b, w].mean():.2f} ± {acc[b, w].std(ddof=1):.2f}' for w in WIDTHS) + ' |')
    a = acc['linear', 256]
    md.append(f'\n{NAMES["linear"]}: {a.mean():.2f} ± {a.std(ddof=1):.2f}')

    stats = {}
    for title, tests in (('Pre-registered tests', PRIMARY), ('Other comparisons (uncorrected p)', SECONDARY)):
        d = [acc[x] - acc[y] for x, y in tests]
        p = [wilcoxon(v).pvalue if np.any(v) else 1. for v in d]
        q = holm(p) if tests is PRIMARY else p
        md += [f'\n## {title}\n', f"| Comparison | Difference in points (95% CI) | Seeds ahead | {'Holm-corrected p' if tests is PRIMARY else 'p'} |",
               '|---|---|---|---|']
        for (x, y), v, pv in zip(tests, d, q):
            lo, hi = boot(v)
            md.append(f'| {label(x)} minus {label(y)} | {v.mean():+.2f} ({lo:+.2f}, {hi:+.2f}) | {(v > 0).sum()}/{len(v)} | {pv:.2g} |')
            stats[f'{x[0]}{x[1]}-{y[0]}{y[1]}'] = {'mean': v.mean(), 'ci': [lo, hi], 'ahead': int((v > 0).sum()), 'p': pv}

    md += ['\n## Tuning: best mean validation accuracy (%) for each encoding, 3 tuning seeds\n',
           '| Middle block | Width | [-1, 1] | [-pi/2, pi/2] | [0, pi] | Chosen settings |', '|---|---|---|---|---|---|']
    for b in list(NAMES)[:-1]:
        for w in WIDTHS:
            cell = []
            for e in ('unit', 'half', 'shift'):
                g = {}
                for r in tuning:
                    if (r['block'], r['width'], r.get('encoding')) == (b, w, e):
                        g.setdefault((r['lr'], r['init']), []).append(100 * r['val_acc'])
                cell.append(f'{max(np.mean(v) for v in g.values()):.2f}')
            c = cfg[b, w]
            md.append(f"| {NAMES[b]} | {w} | {' | '.join(cell)} | lr {c['lr']:g}, {c['encoding']}"
                      + (f", {c['init']} start" if b in ('cz', 'cnot', 'noent') else '') + ' |')

    open(os.path.join(RES, 'summary.md'), 'w').write('\n'.join(md) + '\n')
    json.dump(stats, open(os.path.join(RES, 'stats.json'), 'w'), indent=1)
    print('\n'.join(md))
    figure(acc)


def figure(acc):
    series = {'cz': ('#2a78d6', 'o'), 'cnot': ('#eb6834', 's'), 'matched': ('#1baf7a', '^'), 'none': ('#eda100', 'D')}
    fig, ax = plt.subplots(figsize=(7.2, 4), constrained_layout=True)
    for i, (b, (color, marker)) in enumerate(series.items()):
        x = np.arange(3) + (i - 1.5) * .07
        m, s = np.array([acc[b, w].mean() for w in WIDTHS]), np.array([acc[b, w].std(ddof=1) for w in WIDTHS])
        ax.errorbar(x, m, s, color=color, lw=2, elinewidth=1.2, marker=marker, ms=8, mec='#ffffff', mew=1.5, label=NAMES[b])
    for w, x in zip(WIDTHS, range(3)):
        ax.annotate(f"{acc['cnot', w].mean():.1f}", (x + .02, acc['cnot', w].mean()), xytext=(8, -4), textcoords='offset points',
                    va='top', fontsize=9, color='#0b0b0b')
        rest = [acc[b, w].mean() for b in series if b != 'cnot']
        lo, hi = f'{min(rest):.1f}', f'{max(rest):.1f}'
        ax.annotate(lo if lo == hi else f'{lo} to {hi}', (x, max(rest)), xytext=(0, 17), textcoords='offset points',
                    ha='center', fontsize=9, color='#0b0b0b')
    ax.set_xticks(range(3), ['4', '8', '16']); ax.set_xlim(-.3, 2.3); ax.set_ylim(89.8, 97.3)
    ax.set_xlabel('Qubits, or units in the classical models'); ax.set_ylabel('Test accuracy (%)')
    ax.grid(axis='y', color='#e1e0d9', lw=.8); ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(length=0)
    ax.legend(loc='lower right', frameon=False, fontsize=9)
    fig.savefig(os.path.join(RES, 'accuracy_vs_qubits.png'), dpi=200)


if __name__ == '__main__':
    main()
