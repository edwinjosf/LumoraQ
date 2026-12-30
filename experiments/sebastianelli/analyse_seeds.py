"""The pre-registered comparison of PREREGISTRATION_seeds.md: the 4-qubit circuit against the dense layer in its place,
paired by seed. Writes results/seeds_summary.md and results/seeds_stats.json.

usage: python analyse_seeds.py
"""
import itertools
import json
import os

import numpy as np
from scipy.stats import wilcoxon

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
SEEDS, NEW = range(10), range(3, 10)
REPORTED = 9.                       # points: 92% with the circuit, 82-83% for the classical models of the paper
TITLE = {'rgb': 'RGB', 'ms': '13 bands'}


def acc(bands, model, seeds):
    return np.array([100 * json.load(open(os.path.join(RES, f'{bands}_{model}_e50_s{s}.json')))['test_acc'] for s in seeds])


def boot(d, n=20000):
    g = np.random.RandomState(0)
    return np.percentile(d[g.randint(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5])


def compare(bands, seeds):
    q, c = acc(bands, 'q_realamp', seeds), acc(bands, 'c_match', seeds)
    d = q - c
    lo, hi = boot(d)
    three = [d[list(i)].mean() for i in itertools.combinations(range(len(d)), 3)]
    return {'circuit': q.tolist(), 'dense': c.tolist(), 'diff': d.tolist(), 'mean_diff': d.mean(), 'ci': [lo, hi],
            'seeds_ahead': int((d > 0).sum()), 'p': float(wilcoxon(d).pvalue) if np.any(d) else 1.,
            'three_seed_picks': len(three), 'three_seed_range': [min(three), max(three)],
            'three_seed_circuit_ahead': float(np.mean(np.array(three) > 0))}


def main():
    out = {b: {'all': compare(b, SEEDS), 'new': compare(b, NEW)} for b in TITLE}
    ps = sorted(TITLE, key=lambda b: out[b]['all']['p'])                    # Holm over the two band sets
    out[ps[0]]['holm'] = min(1., 2 * out[ps[0]]['all']['p'])
    out[ps[1]]['holm'] = max(out[ps[0]]['holm'], out[ps[1]]['all']['p'])
    L = ['# Sebastianelli et al.: circuit against dense layer, 10 seeds', '',
         '| Images | Seeds | Circuit | Dense layer | Difference (95% CI) | Seeds ahead | p | Holm p | Verdict |', '|---|---|---|---|---|---|---|---|---|']
    for b in TITLE:
        for part, name in (('all', '0-9'), ('new', '3-9 (new)')):
            r = out[b][part]
            q, c = np.array(r['circuit']), np.array(r['dense'])
            if part == 'all':
                ok = out[b]['holm'] < .05 and r['mean_diff'] > 0
                r['verdict'] = ('supported' if ok else 'not supported') + (
                    f'; a gain of {REPORTED:.0f} points is excluded' if r['ci'][1] < REPORTED else '')
            L.append(f'| {TITLE[b]} | {name} | {q.mean():.2f} ± {q.std(ddof=1):.2f} | {c.mean():.2f} ± {c.std(ddof=1):.2f} | '
                     f'{r["mean_diff"]:+.2f} ({r["ci"][0]:+.2f}, {r["ci"][1]:+.2f}) | {r["seeds_ahead"]} of {len(q)} | {r["p"]:.3f} | '
                     + (f'{out[b]["holm"]:.3f} | {r["verdict"]} |' if part == 'all' else '| descriptive |'))
    L += ['', 'Test accuracy in %, mean ± standard deviation over seeds.', '', '## What three seeds could have shown', '']
    for b in TITLE:
        r = out[b]['all']
        L.append(f'- {TITLE[b]}: over the {r["three_seed_picks"]} ways to pick three of the ten seeds, the mean difference runs from '
                 f'{r["three_seed_range"][0]:+.2f} to {r["three_seed_range"][1]:+.2f}, and the circuit is ahead in {100 * r["three_seed_circuit_ahead"]:.0f}%.')
    with open(os.path.join(RES, 'seeds_summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    with open(os.path.join(RES, 'seeds_stats.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
