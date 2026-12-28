"""Tables, tests and figure for the 13-band runs (results/ms)."""
import glob
import itertools
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from analyse import boot_ci, holm

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
A, B = 'q8-ry-1-bn', 'q8-strong-2-bn@100'
NAMES = {'full512': 'Two-layer classical head', 'relu8': 'Matched classical head', 'relu8@10': 'Matched classical head, 10x rate',
         A: '8-qubit head, stated recipe', B: '8-qubit head, 100x rate', 'q8-noent-2-bn@100': '8 qubits, no entanglement, 100x rate',
         'none8': 'No middle block', 'q4-strong-2-bn@100': '4-qubit head, 100x rate'}
PAPER = {'full512': (95.8, 94.6, 92.1, 87.2), 'relu8': (95.5, 95.0, 93.2, 89.1),
         'q4-strong-2-bn@100': (95.4, 94.8, 93.8, 90.0), B: (95.9, 95.3, 94.4, 91.5)}
FRACS = [0.05, 0.1, 0.2, 0.3]


def load():
    R = {}
    for f in glob.glob(os.path.join(RES, 'ms', 'test_*.json')):
        _, frac, seed = os.path.basename(f)[:-5].split('_')
        for n, r in json.load(open(f)).items():
            R.setdefault((n, float(frac)), {})[int(seed)] = r
    return R


def col(R, n, p, key='test'):
    return 100 * np.array([r[key] for _, r in sorted(R[n, p].items())])


def fmt(a):
    return f'{a.mean():.2f} ± {a.std(ddof=1):.2f}' if len(a) > 1 else f'{a[0]:.2f}'


def main():
    R, md, stats = load(), [], {}
    md.append('## Primary tests, 5% labels\n\n| Recipe | Baseline | 8-qubit | Baseline accuracy | Difference (95% CI) | Draws ahead | Holm p | Paper |\n'
              '|---|---|---|---|---|---|---|---|')
    tests = [('stated', A, 'full512', 4.3), ('stated', A, 'relu8', 2.4), ('suits the circuit', B, 'full512', 4.3),
             ('suits the circuit', B, 'relu8@10', 2.4)]
    D = [col(R, q, .05) - col(R, b, .05) for _, q, b, _ in tests]
    for (rec, q, b, gain), d, p in zip(tests, D, holm(np.array([wilcoxon(d).pvalue for d in D]))):
        lo, hi = boot_ci(d)
        trip = d[np.array(list(itertools.combinations(range(len(d)), 3)))].mean(1)
        stats[f'{q}-{b}'] = dict(n=len(d), mean=d.mean(), ci=[lo, hi], holm_p=p, ahead=int((d > 0).sum()), diffs=d.tolist(),
                                 triples_max=trip.max(), triples_positive=(trip > 0).mean(), triples_gain=(trip >= gain).mean())
        md.append(f'| {rec} | {NAMES[b]} | {fmt(col(R, q, .05))} | {fmt(col(R, b, .05))} | {d.mean():+.2f} ({lo:+.2f}, {hi:+.2f}) | '
                  f'{(d > 0).sum()}/{len(d)} | {p:.2g} | +{gain} |')
    for key, title in (('test', 'Test accuracy (%)'), ('gap', 'Generalization gap (points), as the paper defines it'),
                       ('epoch', 'Best epoch')):
        md.append(f'\n## {title}\n\n| Head | ' + ' | '.join(f'{100 * p:.0f}%' for p in FRACS) + ' |\n' + '|---' * 5 + '|')
        for n in NAMES:
            cells = []
            for p in FRACS:
                if (n, p) not in R:
                    cells.append('-')
                    continue
                a = (col(R, n, p, 'train_running') - col(R, n, p)) if key == 'gap' else col(R, n, p, key) / (100 if key == 'epoch' else 1)
                cells.append(fmt(a) + (f' (n={len(a)})' if key == 'test' else ''))
            md.append(f'| {NAMES[n]} | ' + ' | '.join(cells) + ' |')
    md.append('\n## 8-qubit head (100x rate) minus classical, by label fraction\n\n| Baseline | ' + ' | '.join(f'{100 * p:.0f}%' for p in FRACS)
              + ' |\n' + '|---' * 5 + '|')
    for b in ('full512', 'relu8@10'):
        cells = []
        for p in FRACS:
            if (B, p) not in R:
                cells.append('-')
                continue
            d = col(R, B, p) - col(R, b, p)
            cells.append(f'{d.mean():+.2f} (range {d.min():+.2f} to {d.max():+.2f})')
        md.append(f'| {NAMES[b]} | ' + ' | '.join(cells) + ' |')
    open(os.path.join(RES, 'ms_summary.md'), 'w').write('# 13-band runs: result tables\n\n' + '\n'.join(md) + '\n')
    json.dump(stats, open(os.path.join(RES, 'ms_stats.json'), 'w'), indent=1, default=float)

    if all((B, p) in R for p in FRACS):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharex=True, sharey=True)
        style = {'full512': ('#52514e', 's', 'Two-layer classical'), 'relu8@10': ('#eb6834', 'o', 'Matched classical'),
                 B: ('#2a78d6', 'D', '8 qubits')}
        for n, (c, m, lab) in style.items():
            src = 'relu8' if n == 'relu8@10' else n
            axes[0].plot([5, 10, 20, 30], PAPER[src][::-1], color=c, marker=m, ms=5, lw=2, label=lab)
            a = [col(R, n, p) for p in FRACS]
            axes[1].errorbar([5, 10, 20, 30], [v.mean() for v in a], yerr=[v.std(ddof=1) for v in a], color=c, marker=m, ms=5,
                             lw=2, capsize=3, label=lab)
        for ax, t in zip(axes, ('Reported (Bui and Vo, 3 seeds)', 'Our re-creation (bars: s.d. over draws)')):
            ax.set_title(t, fontsize=10, loc='left')
            ax.set_xticks([5, 10, 20, 30])
            ax.set_xlabel('Training labels used (%)')
            ax.grid(axis='y', color='#e1e0d9', lw=.8)
            ax.spines[['top', 'right']].set_visible(False)
        axes[0].set_ylabel('Test accuracy (%)')
        axes[0].legend(frameon=False, fontsize=9, loc='lower right')
        fig.tight_layout()
        fig.savefig(os.path.join(RES, 'ms_reported_vs_ours.png'), dpi=200)


if __name__ == '__main__':
    main()
    print(open(os.path.join(RES, 'ms_summary.md')).read())
