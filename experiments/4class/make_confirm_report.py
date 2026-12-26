"""Summary tables, tests and figures for step 8 (raw-pixel VQC confirmation study).

Reads results/confirm/*.json, writes results/confirm/confirm_summary.md and figures
results/confirm/fig_*.png. Analysis exactly as in PREREGISTRATION_step8.md.
"""
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results', 'confirm')
MATCHED = ['mlp_tanh', 'mlp_relu', 'cossin', 'cnn']
REFS = ['mlp64_relu', 'svm_rbf', 'logreg']
LABEL = {'vqc': '8-qubit VQC', 'mlp_tanh': 'MLP tanh', 'mlp_relu': 'MLP ReLU', 'cossin': 'cos/sin net',
         'cnn': 'small CNN', 'mlp64_relu': 'MLP 64 hidden (unmatched)', 'svm_rbf': 'RBF SVM (unmatched)',
         'logreg': 'logistic regression', 'comparator': 'best matched classical (chosen on val)'}
ORDER = ['hard4', 'hard6', 'hard8', 'median4', 'easy4', 'randA4', 'randB4']
PRIMARY = 'hard4'
BLUE, GREY, INK, INK2, GRID, AXIS, ORANGE = '#257de0', '#8a8a8a', '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#f47230'


def load():
    runs = {}
    for f in sorted(glob.glob(os.path.join(OUT, '*_s*.json'))):
        r = json.load(open(f))
        runs.setdefault(r['config'], []).append(r)
    for c in runs:
        runs[c].sort(key=lambda r: r['seed'])
    return runs


def comparator(r):
    """Weight-matched model with the best validation accuracy (ties -> fewer weights)."""
    best = max(MATCHED, key=lambda k: (r['models'][k]['val_acc'], -r['models'][k]['params']))
    return best, r['models'][best]


def boot_ci(d, n=20000, seed=0):
    rs = np.random.RandomState(seed)
    m = rs.choice(d, (n, len(d))).mean(1)
    return np.percentile(m, [2.5, 97.5])


def analyse(rs):
    vqc = np.array([r['models']['vqc']['test_acc'] for r in rs]) * 100
    comp = [comparator(r) for r in rs]
    ctest = np.array([c[1]['test_acc'] for c in comp]) * 100
    d = vqc - ctest
    w = stats.wilcoxon(d) if np.any(d != 0) else None
    t = stats.ttest_rel(vqc, ctest)
    # McNemar on pooled test predictions (VQC vs comparator), exact binomial on discordant pairs
    b = c = 0
    for r, (name, cm) in zip(rs, comp):
        y = np.array(r['test_labels'])
        qv = np.array(r['models']['vqc']['test_pred']) == y
        cv = np.array(cm['test_pred']) == y
        b += int(np.sum(qv & ~cv)); c += int(np.sum(~qv & cv))
    mc = stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    per_model = {k: np.array([r['models'][k]['test_acc'] for r in rs]) * 100 for k in ['vqc'] + MATCHED + REFS}
    return {'n': len(rs), 'seeds': [r['seed'] for r in rs], 'vqc': vqc, 'comp': ctest, 'comp_names': [c[0] for c in comp],
            'd': d, 'wilcoxon_p': w.pvalue if w else 1.0, 't_p': t.pvalue, 'ci': boot_ci(d), 'wins': int(np.sum(d > 0)),
            'mcnemar_p': mc, 'mcnemar_bc': (b, c), 'per_model': per_model,
            'params': {k: rs[0]['models'][k]['params'] for k in ['vqc'] + MATCHED + ['mlp64_relu', 'logreg']},
            'n_train': rs[0]['n_train'], 'n_test': rs[0]['n_test']}


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0
    for i, j in enumerate(order):
        run = max(run, min(1, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_primary(a, path):
    models = ['vqc', 'comparator'] + MATCHED + REFS
    vals = dict(a['per_model'])
    vals['comparator'] = a['comp']
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    style(ax)
    rs = np.random.RandomState(0)
    for i, k in enumerate(models):
        v = vals[k]
        col = BLUE if k == 'vqc' else (INK if k == 'comparator' else GREY)
        ax.scatter(v, i + rs.uniform(-0.15, 0.15, len(v)), s=16, color=col, alpha=0.75, edgecolor='white', lw=0.5, zorder=3)
        ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=col, lw=2, zorder=4)
        ax.text(max(vals[m].max() for m in models) + 0.4, i, f'{v.mean():.2f}', va='center', fontsize=9, color=INK)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([LABEL[k] + (f" ({a['params'][k]} w)" if k in a['params'] and k != 'logreg' else '') for k in models], fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel('test accuracy (%), one dot per seed, bar = mean', color=INK2, fontsize=9)
    ax.set_title(f"Hard subset, 4x4 grey pixels, {a['n']} fresh seeds", loc='left', fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_forest(res, path):
    cfgs = [c for c in ORDER if c in res]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(cfgs) + 1.4), dpi=150)
    style(ax)
    ax.axvline(0, color=AXIS, lw=1)
    for i, c in enumerate(cfgs):
        a = res[c]
        m, (lo, hi) = a['d'].mean(), a['ci']
        col = BLUE if c == PRIMARY else INK
        ax.plot([lo, hi], [i, i], color=col, lw=2)
        ax.scatter([m], [i], s=40, color=col, zorder=3)
        ax.scatter(a['d'], [i + 0.22] * len(a['d']), s=6, color=GREY, alpha=0.6, zorder=2)
    ax.set_yticks(range(len(cfgs)))
    ax.set_yticklabels([f"{c[:-1]} {c[-1]}x{c[-1]} (n={res[c]['n']})" for c in cfgs], fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel('VQC minus best weight-matched classical model (pp), mean and 95% bootstrap CI; grey = seeds',
                  color=INK2, fontsize=8.5)
    ax.set_title('Where does the VQC lead hold?', loc='left', fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


NOISE_KEYS = [('acc_exact', 'noiseless (exact <Z>)'), ('acc_shots_only', 'shot noise only'),
              ('acc_noise_x1', 'Kingston noise x1'), ('acc_noise_x1_gain_corrected', 'Kingston x1 + gain correction'),
              ('acc_noise_x2', 'Kingston noise x2'), ('acc_noise_x2_gain_corrected', 'Kingston x2 + gain correction')]


def fig_noise(nz, comp_mean, path):
    rows = nz['rows']
    keys = [k for k in NOISE_KEYS if k[0] in rows[0]]
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(keys) + 1.4), dpi=150)
    style(ax)
    if comp_mean is not None:
        ax.axvline(comp_mean, color=INK, lw=1, ls='--')
        ax.text(comp_mean, -0.75, ' best matched classical', fontsize=8, color=INK2, va='bottom')
    ax.axvline(25, color=AXIS, lw=1)
    for i, (k, lab) in enumerate(keys):
        v = np.array([r[k] for r in rows]) * 100
        col = BLUE if i == 0 else (ORANGE if 'noise' in k and 'corrected' not in k else INK)
        ax.scatter(v, i + np.random.RandomState(i).uniform(-0.15, 0.15, len(v)), s=14, color=col, alpha=0.8, edgecolor='white', lw=0.5, zorder=3)
        ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=col, lw=2, zorder=4)
        ax.text(57, i, f'{v.mean():.1f}', va='center', fontsize=9, color=INK)
    ax.set_xlim(20, 59)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels([k[1] for k in keys], fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel(f"test accuracy (%), hard 4x4, {nz['shots']} shots, one dot per trained VQC; 25% = chance", color=INK2, fontsize=9)
    ax.set_title('Trained VQCs under an ibm_kingston noise model', loc='left', fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    runs = load()
    res = {c: analyse(runs[c]) for c in ORDER if c in runs}
    sec = [c for c in ORDER if c in res and c != PRIMARY]
    adj = dict(zip(sec, holm(np.array([res[c]['wilcoxon_p'] for c in sec])))) if sec else {}
    L = ['# Step 8: is the raw-pixel VQC lead real? (pre-registered confirmation)', '',
         'Protocol: `PREREGISTRATION_step8.md` (committed before the runs). Test split fixed; train/val re-drawn per seed; '
         'every model tuned on validation only; the classical comparator per seed is the weight-matched model with the best '
         'validation accuracy. d = VQC minus comparator, in percentage points.', '']
    if PRIMARY in res:
        a = res[PRIMARY]
        verdict = 'CONFIRMED' if (a['wilcoxon_p'] < 0.05 and np.median(a['d']) > 0) else 'NOT CONFIRMED'
        L += [f"## Primary result (hard subset, 4x4, seeds {a['seeds'][0]}-{a['seeds'][-1]}, n = {a['n']}): **{verdict}**", '',
              f"* VQC {a['vqc'].mean():.2f} ± {a['vqc'].std(ddof=1):.2f} %, comparator {a['comp'].mean():.2f} ± {a['comp'].std(ddof=1):.2f} %",
              f"* d: mean {a['d'].mean():+.2f} pp, median {np.median(a['d']):+.2f} pp, 95 % bootstrap CI [{a['ci'][0]:+.2f}, {a['ci'][1]:+.2f}], VQC ahead on {a['wins']}/{a['n']} seeds",
              f"* Wilcoxon signed-rank p = {a['wilcoxon_p']:.3g} (pre-registered test); paired t p = {a['t_p']:.3g}; "
              f"McNemar on pooled test predictions p = {a['mcnemar_p']:.3g} (VQC-only correct {a['mcnemar_bc'][0]}, comparator-only {a['mcnemar_bc'][1]})",
              f"* Comparator picked on validation: " + ', '.join(f"{k} {a['comp_names'].count(k)}" for k in MATCHED if a['comp_names'].count(k)), '']
    L += ['## All configurations', '',
          '| config | n | VQC | comparator | d mean [95% CI] | ahead | Wilcoxon p | Holm p | RBF SVM | MLP-64 |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for c in ORDER:
        if c not in res:
            continue
        a = res[c]
        hp = '(primary)' if c == PRIMARY else f"{adj[c]:.3g}"
        L.append(f"| {c[:-1]} {c[-1]}x{c[-1]} | {a['n']} | {a['vqc'].mean():.2f} ± {a['vqc'].std(ddof=1):.2f} | "
                 f"{a['comp'].mean():.2f} ± {a['comp'].std(ddof=1):.2f} | {a['d'].mean():+.2f} [{a['ci'][0]:+.2f}, {a['ci'][1]:+.2f}] | "
                 f"{a['wins']}/{a['n']} | {a['wilcoxon_p']:.3g} | {hp} | {a['per_model']['svm_rbf'].mean():.2f} | {a['per_model']['mlp64_relu'].mean():.2f} |")
    L += ['', '## Every model, mean ± std test accuracy (%)', '',
          '| config | ' + ' | '.join(LABEL[k] for k in ['vqc'] + MATCHED + REFS) + ' |',
          '|---|' + '---|' * (1 + len(MATCHED) + len(REFS))]
    for c in ORDER:
        if c not in res:
            continue
        a = res[c]
        L.append(f"| {c} | " + ' | '.join(f"{a['per_model'][k].mean():.2f} ± {a['per_model'][k].std(ddof=1):.2f}" for k in ['vqc'] + MATCHED + REFS) + ' |')
    L += ['', 'Weights per model: ' + '; '.join(
        f"{c}: " + ', '.join(f"{k} {res[c]['params'][k]}" for k in ['vqc'] + MATCHED + ['mlp64_relu']) for c in ORDER if c in res), '']
    parts = sorted(glob.glob(os.path.join(OUT, 'noise_hard4*.json')))
    if parts:
        nz = json.load(open(parts[0]))
        nz['rows'] = sorted((r for p in parts for r in json.load(open(p))['rows']), key=lambda r: r['seed'])
        rows, dp = nz['rows'], nz['device']
        L += ['## Under IBM noise (hard 4x4, descriptive)', '',
              f"Noise model from the {dp['backend']} calibration snapshot for the physical qubits the transpiler picks "
              f"({dp['physical_qubits']}). The 8-qubit CNOT ring is not native on heavy-hex, so routing turns 24 CNOTs into "
              f"{dp['cz_count']} CZs on {len(dp['active_qubits'])} qubits; circuit duration {dp['duration_no_meas'] * 1e6:.1f} us; "
              f"{nz['shots']} shots per image. 'x2' doubles every error rate (our Kingston/Fez runs lost about 2x what "
              "calibration predicted). Gain correction rescales each <Z_i> by a factor fitted on 200 validation images "
              "(a calibration run); it uses no test data.", '',
              '| setting | test accuracy (%) | drop vs noiseless (pp) |', '|---|---|---|']
        ex = np.array([r['acc_exact'] for r in rows]) * 100
        for k, lab in NOISE_KEYS:
            if k in rows[0]:
                v = np.array([r[k] for r in rows]) * 100
                L.append(f"| {lab} | {v.mean():.2f} ± {v.std(ddof=1):.2f} | {np.mean(v - ex):+.2f} |")
        L.append(f"\n<Z> magnitudes shrink to {np.mean([r['z_ratio_x1'] for r in rows]):.2f} (x1) and "
                 f"{np.mean([r['z_ratio_x2'] for r in rows]):.2f} (x2) of their noiseless size. n = {len(rows)} trained VQCs.")
        cm = res[PRIMARY]['comp'].mean() if PRIMARY in res else None
        if cm is not None:
            L.append(f"Best weight-matched classical model on the same task: {cm:.2f} %.")
        L.append('')
        fig_noise(nz, cm, os.path.join(OUT, 'fig_noise.png'))
    open(os.path.join(OUT, 'confirm_summary.md'), 'w').write('\n'.join(L))
    if PRIMARY in res:
        fig_primary(res[PRIMARY], os.path.join(OUT, 'fig_primary_hard4.png'))
    fig_forest(res, os.path.join(OUT, 'fig_configs.png'))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
