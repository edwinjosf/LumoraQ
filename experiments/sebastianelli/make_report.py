"""Summarise results/*.json of the Sebastianelli re-creation into results/summary.md (+ summary.json).
Paired t-tests compare each model with q_realamp on the same seeds (same split, same init seed)."""
import glob
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results')
NAMES = {'q_realamp': '4-qubit Real Amplitudes circuit (8 angles)', 'c_match': 'same model, circuit -> Linear(8,16)',
         'q_bell': '4-qubit Bell circuit', 'q_noent': '4-qubit circuit, no entanglement',
         'c_v1': 'Classical v1 (8-16 dense)', 'c_v2': 'Classical v2 (128-64-32 dense)'}
PAPER = {'q_realamp': '92', 'c_match': '--', 'q_bell': '84', 'q_noent': '79', 'c_v1': '82-83', 'c_v2': '83'}


def main():
    rows = [json.load(open(f)) for f in glob.glob(os.path.join(OUT, '*_e*_s*.json'))]
    lines, summ = [], {}
    for bands, title in (('ms', '13 bands (EuroSAT MS)'), ('rgb', 'RGB (EuroSAT jpg, as in the authors\' code)')):
        rs = [r for r in rows if r['bands'] == bands]
        if not rs:
            continue
        lines += [f'## {title}', '', '| model | params | test acc. % (mean ± sd) | n | seeds | paper % | diff. vs Real Amp. (paired p) |',
                  '|---|---|---|---|---|---|---|']
        ref = {r['seed']: r['test_acc'] for r in rs if r['model'] == 'q_realamp'}
        for m in NAMES:
            mr = sorted((r for r in rs if r['model'] == m), key=lambda r: r['seed'])
            if not mr:
                continue
            a = np.array([r['test_acc'] for r in mr]) * 100
            sd = a.std(ddof=1) if len(a) > 1 else 0.0
            cmp = ''
            common = [r['seed'] for r in mr if r['seed'] in ref]
            if m != 'q_realamp' and len(common) >= 2:
                d = np.array([next(r['test_acc'] for r in mr if r['seed'] == s) - ref[s] for s in common]) * 100
                p = stats.ttest_rel(d, np.zeros_like(d)).pvalue if d.std() > 0 else float('nan')
                cmp = f'{d.mean():+.2f} pts (p={p:.3f}, n={len(d)})'
            lines.append(f'| {NAMES[m]} | {mr[0]["trainable_params"]} | {a.mean():.2f} ± {sd:.2f} | {len(a)} | '
                         f'{",".join(str(r["seed"]) for r in mr)} | {PAPER[m]} | {cmp} |')
            summ[f'{bands}/{m}'] = {'mean': a.mean(), 'sd': sd, 'n': len(a), 'accs': a.tolist(),
                                    'mean_best_epoch': float(np.mean([r['best_epoch'] for r in mr])),
                                    'f1_mean': {c: float(np.mean([r['f1_per_class'][c] for r in mr]))
                                                for c in mr[0]['f1_per_class']}}
        lines.append('')
        lines += ['Per-class F1 (mean over seeds):', '',
                  '| model | ' + ' | '.join(c[:6] for c in rs[0]['f1_per_class']) + ' |',
                  '|---|' + '---|' * len(rs[0]['f1_per_class'])]
        for m in NAMES:
            k = f'{bands}/{m}'
            if k in summ:
                lines.append(f'| {m} | ' + ' | '.join(f'{v:.2f}' for v in summ[k]['f1_mean'].values()) + ' |')
        lines.append('')
    with open(os.path.join(OUT, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('# Sebastianelli et al. re-creation from the authors\' code (50 epochs, Adam 2e-4, 70/15/15 split)\n\n'
                + '\n'.join(lines))
    with open(os.path.join(OUT, 'summary.json'), 'w') as f:
        json.dump(summ, f, indent=1)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
