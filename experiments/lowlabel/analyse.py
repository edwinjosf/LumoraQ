"""Tables, tests and figures from results/final and results/finetune."""
import glob
import itertools
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
NAMES = {'vqc8': '8-qubit circuit', 'tanh8': 'Matched dense, 8 units', 'fc': 'Standard linear head',
         'vqc4': '4-qubit circuit', 'tanh4': 'Matched dense, 4 units', 'none8': 'No middle block, 8 units',
         'noent8': '8 qubits, no entanglement', 'relu8': 'Matched dense, 8 units, ReLU',
         'basic8': '8 qubits, basic entangler', 'reup8': '8 qubits, data re-uploading'}
FRACS = [0.05, 0.1, 0.2, 0.3]


def load():
    out = {}
    for f in glob.glob(os.path.join(RES, 'final', '*.json')):
        name = os.path.basename(f)[:-5]
        feats, kind, frac = name.rsplit('_', 2)
        out[feats, kind, float(frac)] = json.load(open(f))
    return out


def acc(R, feats, kind, frac, key='test_acc'):
    return 100 * np.array(R[feats, kind, frac][key])


def boot_ci(d, n=20000):
    g = np.random.RandomState(0)
    return np.percentile(d[g.randint(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5])


def holm(p):
    order, out, run = np.argsort(p), np.empty(len(p)), 0
    for k, i in enumerate(order):
        run = max(run, min(1, p[i] * (len(p) - k)))
        out[i] = run
    return out


def pm(a):
    return f'{a.mean():.2f} ± {a.std(ddof=1):.2f}'


def main():
    R, md, stats = load(), [], {}
    md.append('## Primary tests: 5% labels, 20 draws\n')
    md.append('| Input | Baseline | 8-qubit circuit | Baseline accuracy | Difference (95% CI) | Draws ahead | Holm p |')
    md.append('|---|---|---|---|---|---|---|')
    tests = [(f, b) for f in ('he_64', 'he_224') for b in ('tanh8', 'fc')]
    diffs = [acc(R, f, 'vqc8', .05) - acc(R, f, b, .05) for f, b in tests]
    ps = holm(np.array([wilcoxon(d).pvalue for d in diffs]))
    for (f, b), d, p in zip(tests, diffs, ps):
        lo, hi = boot_ci(d)
        stats[f'{f}_vqc8-{b}'] = {'mean': d.mean(), 'ci': [lo, hi], 'holm_p': p, 'ahead': int((d > 0).sum())}
        md.append(f"| {f.split('_')[1]} px | {NAMES[b]} | {pm(acc(R, f, 'vqc8', .05))} | {pm(acc(R, f, b, .05))} | "
                  f'{d.mean():+.2f} ({lo:+.2f}, {hi:+.2f}) | {(d > 0).sum()}/{len(d)} | {p:.2g} |')

    main_heads = ['fc', 'tanh8', 'none8', 'relu8', 'noent8', 'vqc8', 'tanh4', 'vqc4']
    for f in ('he_64', 'he_224'):
        md.append(f"\n## Test accuracy (%), frozen backbone, {f.split('_')[1]} px\n")
        md.append('| Head | Weights | ' + ' | '.join(f'{100 * p:.0f}%' for p in FRACS) + ' |')
        md.append('|---' * (2 + len(FRACS)) + '|')
        for k in main_heads:
            md.append(f"| {NAMES[k]} | {R[f, k, .05]['n_weights']:,} | " +
                      ' | '.join(pm(acc(R, f, k, p)) for p in FRACS) + ' |')
        md.append(f'\n8-qubit circuit minus baseline (points, 95% CI):\n')
        md.append('| Baseline | ' + ' | '.join(f'{100 * p:.0f}%' for p in FRACS) + ' |')
        md.append('|---' * (1 + len(FRACS)) + '|')
        for b in ('fc', 'tanh8'):
            row = []
            for p in FRACS:
                d = acc(R, f, 'vqc8', p) - acc(R, f, b, p)
                lo, hi = boot_ci(d)
                row.append(f'{d.mean():+.2f} ({lo:+.2f}, {hi:+.2f})')
            md.append(f'| {NAMES[b]} | ' + ' | '.join(row) + ' |')
        md.append('\nGeneralization gap at 5% (accuracy on labelled images minus test):\n')
        md.append('| Head | Labelled | Test | Gap |\n|---|---|---|---|')
        for k in main_heads:
            a, t = acc(R, f, k, .05, 'train_acc'), acc(R, f, k, .05)
            md.append(f'| {NAMES[k]} | {a.mean():.2f} | {t.mean():.2f} | {(a - t).mean():.2f} |')

    md.append('\n## Other settings at 5% labels\n')
    cols = [('he_64', '64 px'), ('he_224', '224 px'), ('rsb_224', '224 px, other weights'),
            ('shared_he_64', '64 px, one untuned recipe'), ('shared_he_224', '224 px, one untuned recipe')]
    md.append('| Head | ' + ' | '.join(c[1] for c in cols) + ' |\n' + '|---' * (1 + len(cols)) + '|')
    for k in main_heads + ['basic8', 'reup8']:
        md.append(f'| {NAMES[k]} | ' + ' | '.join(
            pm(acc(R, c, k, .05)) if (c, k, .05) in R else '-' for c, _ in cols) + ' |')

    md.append('\n## Could three seeds show the reported gain by chance?\n')
    md.append('Share of all 1,140 three-draw subsets of our 20 draws in which the circuit leads by at least the '
              'reported gain.\n')
    md.append('| Setting | Circuit | Baseline | Labels | Mean difference, 20 draws | Largest three-draw lead | Lead > 0 | Lead ≥ reported gain |\n|---|---|---|---|---|---|---|---|')
    trip = np.array(list(itertools.combinations(range(20), 3)))
    # the last three pairs were added after seeing the results and are labelled as such in REPORT.md
    pairs = [('vqc8', 'fc'), ('vqc8', 'tanh8'), ('vqc4', 'fc'), ('vqc4', 'tanh4'), ('noent8', 'tanh8')]
    for c, label in cols:
        for q, b in pairs:
            for p, gain in ((.05, 4.3), (.1, 2.3)):
                if (c, q, p) not in R:
                    continue
                d = acc(R, c, q, p) - acc(R, c, b, p)
                m = d[trip].mean(1)
                stats[f'triples_{c}_{q}-{b}_{p}'] = {'mean': d.mean(), 'max': m.max(), 'share_pos': (m > 0).mean(),
                                                    'share_gain': (m >= gain).mean()}
                md.append(f'| {label} | {NAMES[q]} | {NAMES[b]} | {100 * p:.0f}% | {d.mean():+.2f} | {m.max():+.2f} | '
                          f'{100 * (m > 0).mean():.1f}% | {100 * (m >= gain).mean():.1f}% (≥ {gain}) |')

    ft = {}
    for k in main_heads:
        p = os.path.join(RES, 'finetune', f'final_{k}.json')
        if os.path.exists(p):
            ft[k] = 100 * np.array([v for _, v in sorted(json.load(open(p)).items(), key=lambda kv: int(kv[0].split('_')[0]))])
    if 'vqc8' in ft:
        md.append(f"\n## Whole backbone fine-tuned, 5% labels, 64 px, {len(ft['vqc8'])} draws\n")
        md.append('| Head | Test accuracy | 8-qubit circuit minus this head (95% CI) |\n|---|---|---|')
        for k, a in ft.items():
            cell = '-'
            if k != 'vqc8':
                d = ft['vqc8'] - a
                lo, hi = boot_ci(d)
                stats[f'finetune_vqc8-{k}'] = {'mean': d.mean(), 'ci': [lo, hi], 'p': wilcoxon(d).pvalue}
                cell = f'{d.mean():+.2f} ({lo:+.2f}, {hi:+.2f})'
            md.append(f'| {NAMES[k]} | {pm(a)} | {cell} |')

    open(os.path.join(RES, 'summary.md'), 'w').write('# Low-label heads: result tables\n\n' + '\n'.join(md) + '\n')
    json.dump(stats, open(os.path.join(RES, 'stats.json'), 'w'), indent=1, default=float)

    style = {'fc': ('#52514e', 's'), 'tanh8': ('#eb6834', 'o'), 'vqc8': ('#2a78d6', 'D')}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharex=True)
    for ax, f in zip(axes, ('he_64', 'he_224')):
        for k, (c, m) in style.items():
            a = np.array([acc(R, f, k, p) for p in FRACS])
            ax.errorbar([5, 10, 20, 30], a.mean(1), yerr=a.std(1, ddof=1), color=c, marker=m, ms=5, lw=2,
                        capsize=3, label=NAMES[k])
        ax.set_title(f"ResNet50 features at {f.split('_')[1]} px", fontsize=10, loc='left')
        ax.set_xticks([5, 10, 20, 30])
        ax.set_xlabel('Training labels used (%)')
        ax.grid(axis='y', color='#e1e0d9', lw=.8)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Test accuracy (%)')
    axes[1].legend(frameon=False, fontsize=9, loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(RES, 'accuracy_vs_labels.png'), dpi=200)


if __name__ == '__main__':
    main()
    print(open(os.path.join(RES, 'summary.md')).read())
