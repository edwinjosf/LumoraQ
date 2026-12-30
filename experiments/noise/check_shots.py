"""Does it matter that run.py draws the shots of each output separately? On a chip, all qubits are read in the same shot.

    python check_shots.py      # tuning seed 900, validation images, perfect gates -> results/check_shots.json
"""
import json
import os
import sys

import numpy as np
import pennylane as qml
import torch

from run import CLASSES, RES, SHOTS, data, saved
from chip import Chip, sample
from heads import Head
from step2_sweep import train_head

REPEATS = 5


def joint(kind, n, x, w, seed):
    dev = qml.device('default.qubit', wires=n, seed=seed)

    @qml.set_shots(SHOTS)
    @qml.qnode(dev)
    def f(x):
        qml.AngleEmbedding(x, wires=range(n), rotation='Y')
        for layer in range(2):
            for q in range(n):
                qml.RX(w[layer, q], wires=q)
            for q in range(n):
                (qml.CZ if kind == 'cz' else qml.CNOT)(wires=[q, (q + 1) % n])
        return [qml.expval(qml.PauliZ(q)) for q in range(n)]
    return np.stack(f(x), 1)


def main():
    out = []
    for dataset, kind, n in [(d, k, n) for d in CLASSES for k in ('cz', 'cnot') for n in (4, 8)]:
        cfg = next(r for r in saved(dataset, 'final.json') if (r['block'], r['width']) == (kind, n))
        d, F, y = data(dataset, False)
        torch.manual_seed(900)
        head = Head(kind, n, cfg['encoding'], cfg['init'], CLASSES[dataset])
        train_head(head, d['train'], d['ytr'], d['val'], d['yva'], cfg['lr'], seed=900)
        head.eval()
        with torch.no_grad():
            x, w = (head.pre(F) * head.scale + head.offset).double().numpy(), head.w.double().numpy()
            z = Chip(kind, n, 0).expz(x, w)

            def acc(v):
                return 100 * (head.post(torch.tensor(v, dtype=torch.float32)).argmax(1) == y).float().mean().item()
            a = [acc(sample(z, SHOTS, np.random.default_rng(i))) for i in range(REPEATS)]
            b = [acc(joint(kind, n, x, w, i)) for i in range(REPEATS)]
        out.append({'dataset': dataset, 'kind': kind, 'n': n, 'separate': round(float(np.mean(a)), 3), 'same_shots': round(float(np.mean(b)), 3)})
        print(out[-1], flush=True)
    with open(os.path.join(RES, 'check_shots.json'), 'w') as f:
        f.write('[\n' + ',\n'.join(json.dumps(r) for r in out) + '\n]\n')


if __name__ == '__main__':
    main()
