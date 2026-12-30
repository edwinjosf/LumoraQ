"""Tables, tests and figure, with the analysis of experiments/qubits16 applied to this folder's results."""
import importlib.util
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('first_study', os.path.join(HERE, '..', 'qubits16', 'analyse.py'))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
A.RES = os.path.join(HERE, 'results')
ACC = {}


def figure(acc):
    ACC.update(acc)
    series = {'cz': ('#2a78d6', 'o'), 'cnot': ('#eb6834', 's'), 'matched': ('#1baf7a', '^'), 'none': ('#eda100', 'D')}
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    # no connecting lines: joined side-by-side markers would make the leftmost series look ahead on a steep rise
    for i, (b, (color, marker)) in enumerate(series.items()):
        x = np.arange(3) + (i - 1.5) * .2
        m, s = (np.array([f(acc[b, w]) for w in A.WIDTHS]) for f in (np.mean, lambda v: np.std(v, ddof=1)))
        ax.errorbar(x, m, s, color=color, ls='none', elinewidth=1.6, marker=marker, ms=9, mec='#ffffff', mew=1.5, label=A.NAMES[b])
        for xi, mi, si in zip(x, m, s):
            ax.annotate(f'{mi:.1f}', (xi, mi - si), xytext=(0, -8), textcoords='offset points', ha='center', va='top', fontsize=9, color='#0b0b0b')
    top = acc['linear', 256].mean()
    ax.axhline(top, color='#6f6e69', lw=1.2, ls=(0, (4, 3)))
    ax.annotate(f'All 256 features, linear layer: {top:.1f}', (-.42, top), xytext=(0, 5), textcoords='offset points', fontsize=9, color='#0b0b0b')
    ax.set_xticks(range(3), ['4', '8', '16']); ax.set_xlim(-.45, 2.45); ax.set_ylim(38, 81)
    ax.set_xlabel('Qubits, or units in the classical models'); ax.set_ylabel('Test accuracy (%)')
    ax.grid(axis='y', color='#e1e0d9', lw=.8); ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(length=0)
    ax.legend(loc='lower right', frameon=False, fontsize=9)
    fig.savefig(os.path.join(A.RES, 'accuracy_vs_qubits.png'), dpi=200)


if __name__ == '__main__':
    A.figure = figure
    A.main()
    d = (ACC['cz', 16] - ACC['cz', 8]) - (ACC['none', 16] - ACC['none', 8])
    lo, hi = A.boot(d)
    line = (f'\nGain from 8 to 16 with the CZ circuit, minus the same gain with no middle block: {d.mean():+.2f} ({lo:+.2f}, {hi:+.2f}), '
            f'positive in {(d > 0).sum()}/{len(d)} seeds. Descriptive.')
    with open(os.path.join(A.RES, 'summary.md'), 'a') as f:
        f.write(line + '\n')
    s = json.load(open(os.path.join(A.RES, 'stats.json')))
    s['extra_gain_cz_over_none'] = {'mean': d.mean(), 'ci': [lo, hi], 'ahead': int((d > 0).sum())}
    json.dump(s, open(os.path.join(A.RES, 'stats.json'), 'w'), indent=1)
    print(line)
