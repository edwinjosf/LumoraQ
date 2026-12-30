"""Tables, tests and figure -> results/summary.md, stats.json, noise_levels.png"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from run import RES, SCALES, saved

NAMES = {'eurosat': 'EuroSAT', 'resisc45': 'RESISC45'}
KINDS = {'cz': 'CZ ring', 'noent': 'No entanglement', 'cnot': 'CNOT ring', 'cz_full': 'CZ ring, last ring run on the chip'}
MAIN = 'x2_corrected'
runs = json.load(open(os.path.join(RES, 'final.json')))
classical = {d: saved(d, 'final.json') for d in NAMES}


def get(d, kind, n, col='exact'):
    if kind in ('matched', 'none', 'dense'):
        return 100 * np.array([r['test_acc'] for s in range(10) for r in classical[d] if (r['block'], r['width'], r['seed']) == (kind, n, s)])
    return 100 * np.array([r[col] for s in range(10) for r in runs if (r['dataset'], r['kind'], r['n'], r['seed']) == (d, kind, n, s)])


def compare(a, b):
    d = a - b
    assert len(d) == 10
    boot = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
    return {'mean': d.mean(), 'lo': np.percentile(boot, 2.5), 'hi': np.percentile(boot, 97.5), 'ahead': int((d > 1e-9).sum()), 'behind': int((d < -1e-9).sum()),
            'p': float(wilcoxon(d.round(6)).pvalue) if np.any(np.abs(d) > 1e-9) else 1.}


def holm(ps):
    out, worst = [0.] * len(ps), 0.
    for i, j in enumerate(np.argsort(ps)):
        worst = max(worst, min(1., ps[j] * (len(ps) - i)))
        out[j] = worst
    return out


def cell(v):
    return f'{v.mean():.2f} ± {v.std(ddof=1):.2f}'


def diff(t):
    return f"{t['mean']:+.2f} ({t['lo']:+.2f}, {t['hi']:+.2f})"


def figure():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True)
    x = (0, *SCALES)
    for ax, d in zip(axes, NAMES):
        for k, n, color, marker in (('cz', 16, '#257de0', 'o'), ('cnot', 8, '#f47230', 's')):
            for suffix, style, face in (('', (0, (4, 3)), '#ffffff'), ('_corrected', '-', color)):
                m = [get(d, k, n).mean()] + [get(d, k, n, f'x{s}{suffix}').mean() for s in SCALES]
                ax.plot(x, m, color=color, ls=style, lw=2, marker=marker, ms=7, mfc=face, mec=color, mew=1.5, zorder=3 if suffix else 2)
                if (d, k, suffix) != ('eurosat', 'cz', ''):                 # 95.8, hidden behind the corrected line
                    ax.annotate(f'{m[-1]:.1f}', (10, m[-1]), xytext=(9, 0), textcoords='offset points', va='center', fontsize=9, color='#191919')
        ax.set(title=f'{NAMES[d]}, {10 if d == "eurosat" else 45} classes', xlabel='Error rates, relative to the chip', xticks=x, xlim=(-.4, 11.6), ylim=(0, 104))
        ax.set_xticklabels(['none', '×1', '×2', '×5', '×10'])
        ax.grid(axis='y', color='#e1e0d9', lw=.8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(length=0, colors='#666666')
        ax.title.set_fontsize(11)
    axes[0].set_ylabel('Test accuracy (%)')
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color='#257de0', marker='o', lw=2, ms=7, label='CZ circuit, 16 qubits'), Line2D([], [], color='#f47230', marker='s', lw=2, ms=7, label='CNOT circuit, 8 qubits'),
               Line2D([], [], color='#191919', lw=2, label='Corrected'),
               Line2D([], [], color='#191919', lw=2, ls=(0, (4, 3)), label='Not corrected')]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=9, columnspacing=1.4, handlelength=2.2)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(os.path.join(RES, 'noise_levels.png'), dpi=160)


def main():
    tests = {}
    for d in NAMES:
        tests[f'{NAMES[d]}: noisy minus the same circuit without noise'] = compare(get(d, 'cz', 16, MAIN), get(d, 'cz', 16))
    for d in NAMES:
        tests[f'{NAMES[d]}: noisy minus the classical block of the same size'] = compare(get(d, 'cz', 16, MAIN), get(d, 'matched', 16))
    for t, p in zip(tests.values(), holm([t['p'] for t in tests.values()])):
        t['p_holm'] = p
    L = ['## Primary tests: 16-qubit CZ circuit, noise level 2, corrected', '', '| Test | Difference in points (95% CI) | Seeds ahead | behind | Holm-corrected p |', '|---|---|---|---|---|']
    L += [f"| {k} | {diff(t)} | {t['ahead']} of 10 | {t['behind']} of 10 | {t['p_holm']:.2g} |" for k, t in tests.items()]
    stats = {'primary': tests, 'loss': {}, 'entanglement': {}}
    circuits = [(k, n) for k in KINDS for n in (4, 8, 16) if len(get('eurosat', k, n))]
    for d in NAMES:
        L += ['', f'## {NAMES[d]}: test accuracy (%), mean ± standard deviation over 10 seeds', '',
              '| Circuit | Qubits | No noise | Shots only | ' + ' | '.join(f'Level {s} | corrected' for s in SCALES) + ' |', '|---|---|' + '---|' * (2 + 2 * len(SCALES))]
        for k, n in circuits:
            cols = ['exact', 'shots_only'] + [c for s in SCALES for c in (f'x{s}', f'x{s}_corrected')]
            L.append(f'| {KINDS[k]} | {n} | ' + ' | '.join(cell(get(d, k, n, c)) for c in cols) + ' |')
        for k, name in (('matched', 'Classical block, same size'), ('none', 'Nothing')):
            L += [f'| {name} | {n} | {cell(get(d, k, n))} |' + ' |' * (1 + 2 * len(SCALES)) for n in (4, 8, 16)]
    L += ['', '## Loss against the same circuit without noise, in points (95% CI)', '', '| Dataset | Circuit | Qubits | Signal left at level 2 | Level 1, corrected | Level 2 | Level 2, corrected | Level 10, corrected |', '|---|---|---|---|---|---|---|---|']
    for d in NAMES:
        for k, n in circuits:
            t = {c: compare(get(d, k, n, c), get(d, k, n)) for c in ('shots_only', 'x1', 'x1_corrected', 'x2', 'x2_corrected', 'x5_corrected', 'x10', 'x10_corrected')}
            stats['loss'][f'{d} {k} {n}'] = t
            L.append(f'| {NAMES[d]} | {KINDS[k]} | {n} | {np.median(get(d, k, n, "x2_signal")) / 100:.2f} | ' + ' | '.join(diff(t[c]) for c in ('x1_corrected', 'x2', 'x2_corrected', 'x10_corrected')) + ' |')
    L += ['', '## CZ ring minus no entanglement, in points (95% CI), uncorrected p', '', '| Dataset | Qubits | No noise | Level 2, corrected | Level 10, corrected |', '|---|---|---|---|---|']
    for d in NAMES:
        for n in (4, 8, 16):
            t = {c: compare(get(d, 'cz', n, c), get(d, 'noent', n, c)) for c in ('exact', MAIN, 'x10_corrected')}
            stats['entanglement'][f'{d} {n}'] = t
            L.append(f'| {NAMES[d]} | {n} | ' + ' | '.join(f"{diff(v)}, p {v['p']:.2g}" for v in t.values()) + ' |')
    L += ['', '"Signal left" is the slope of the correction line, averaged over outputs, median over seeds. In 3 CNOT runs one output never changes, which makes its slope meaningless.']
    open(os.path.join(RES, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(stats, open(os.path.join(RES, 'stats.json'), 'w'), indent=1)
    figure()
    print('\n'.join(L))


if __name__ == '__main__':
    main()
