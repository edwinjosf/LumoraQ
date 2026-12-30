"""Collect the seed-by-seed differences behind every planned circuit-against-classical comparison with at least 10 seeds.

Included: every primary test in the studies' plans that sets a quantum circuit against a classical model, or against the same network
without the circuit, and has 10 or more seeds. Left out: tests between circuits of different sizes, and secondary comparisons.
Files are read from fixed commits, because some studies are not merged yet.

usage: python collect.py     -> results/differences.json
"""
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN, LOW, QUC, SEB, RES = '6c09b5c', 'a352932', 'aeb5f92', '573afc8', '8f15f84'     # dev and the four study branches
S10, S20 = range(10), range(20)


def read(commit, path):
    return json.loads(subprocess.check_output(['git', 'show', f'{commit}:experiments/{path}'], cwd=HERE))


def per_seed(commit, pattern, key, seeds=S10):
    return [100 * read(commit, pattern.format(s))[key] for s in seeds]


def raw_pixels():
    """The classical model is the one of four same-size models with the best validation accuracy, chosen per seed as planned."""
    q, c = [], []
    for s in range(100, 120):
        m = read(MAIN, f'4class/results/confirm/hard4_s{s}.json')['models']
        best = max(('mlp_tanh', 'mlp_relu', 'cossin', 'cnn'), key=lambda k: (m[k]['val_acc'], -m[k]['params']))
        q.append(100 * m['vqc']['test_acc']); c.append(100 * m[best]['test_acc'])
    return q, c


def heads(commit, path, block):
    r = {x['seed']: 100 * x['test_acc'] for x in read(commit, path) if (x['block'], x['width']) == (block, 16)}
    return [r[s] for s in S10]


def main():
    out = []

    def add(study, control, q, c, reported=None, note=''):
        assert len(q) == len(c) >= 10
        out.append({'study': study, 'control': control, 'reported_gain': reported, 'note': note, 'circuit': q, 'classical': c,
                    'diff': [a - b for a, b in zip(q, c)]})

    for bands, name in (('rgb', 'RGB'), ('ms', '13 bands')):
        q, c = (per_seed(SEB, f'sebastianelli/results/{bands}_{m}_e50_s{{}}.json', 'test_acc') for m in ('q_realamp', 'c_match'))
        add(f'Sebastianelli, {name}', 'dense layer', q, c, 9., 'reported against other classical models')
    qmc = {m: per_seed(MAIN, f'qmcnet/results/final/{m}_s{{}}.json', 'test_acc_last') for m in ('qmc', 'dense', 'none')}
    add('QMC-Net', 'same-size block', qmc['qmc'], qmc['dense'])
    add('QMC-Net', 'no circuit', qmc['qmc'], qmc['none'], 93.80 - 84.54)
    quc = {m: per_seed(QUC, f'qucnet/results/final/{m}_s{{}}.json', 'acc') for m in ('qucnet', 'trig', 'tile')}
    add('QuCNet, 50 epochs', 'same-size block', quc['qucnet'], quc['trig'])
    add('QuCNet, 50 epochs', 'no circuit', quc['qucnet'], quc['tile'], .78)
    q, c = (per_seed(QUC, f'qucnet/results/long/{m}_s{{}}.json', 'acc') for m in ('qucnet', 'tile'))
    add('QuCNet, 200 epochs', 'no circuit', q, c, .78, 'planned test on seeds 2 to 9; all ten are used here')
    ms = [read(LOW, f'lowlabel/results/ms/test_0.05_{s}.json') for s in S10]
    for recipe, circuit, same in (("authors' recipe", 'q8-ry-1-bn', 'relu8'), ('better recipe', 'q8-strong-2-bn@100', 'relu8@10')):
        for name, control, gain in (('same-size head', same, 2.4), ('two-layer head', 'full512', 4.3)):
            add(f'Bui and Vo, {recipe}', name, [100 * r[circuit]['test'] for r in ms], [100 * r[control]['test'] for r in ms], gain)
    for size in (64, 224):
        low = {m: [100 * v for v in read(MAIN, f'lowlabel/results/final/he_{size}_{m}_0.05.json')['test_acc']] for m in ('vqc8', 'tanh8', 'fc')}
        add(f'Bui and Vo, first study, {size} px', 'same-size head', low['vqc8'], low['tanh8'], 2.4)
        add(f'Bui and Vo, first study, {size} px', 'linear head', low['vqc8'], low['fc'])
    add('Raw pixels, 4 classes', 'best same-size model', *raw_pixels())
    for commit, folder, name in ((MAIN, 'qubits16', '16 qubits, EuroSAT'), (RES, 'resisc45', '16 qubits, RESISC45')):
        for block, control in (('matched', 'same-size block'), ('none', 'no circuit')):
            add(name, control, heads(commit, f'{folder}/results/final.json', 'cz'), heads(commit, f'{folder}/results/final.json', block))
    with open(os.path.join(HERE, 'results', 'differences.json'), 'w') as f:
        json.dump(out, f, indent=1)
    for r in out:
        d = r['diff']
        print(f"{r['study']:34s} {r['control']:22s} n={len(d):2d}  mean {sum(d) / len(d):+7.2f}  ahead {sum(v > 0 for v in d)}")


if __name__ == '__main__':
    main()
