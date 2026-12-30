"""python -m pytest test_noise.py     (the checks against Qiskit are skipped where it is not installed)"""
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'qubits16')]
from chip import IDEAL, PAULIS, Chip, load, noisy_gate, sample  # noqa: E402
from heads import Head  # noqa: E402

ALL = [('cz', 4), ('cz', 8), ('cz', 16), ('noent', 4), ('noent', 8), ('noent', 16), ('cnot', 4), ('cnot', 8), ('cz_full', 16)]


def inputs(n, N=5):
    rng = np.random.default_rng(n)
    return rng.uniform(-3, 3, (N, n)), rng.uniform(0, 2 * np.pi, (2, n))


@pytest.mark.parametrize('kind,n', ALL)
def test_perfect_chip_gives_the_trained_circuit(kind, n):
    x, w = inputs(n)
    h = Head(kind.removesuffix('_full'), n).double()
    h.w.data = torch.tensor(w)
    with torch.no_grad():
        assert np.allclose(Chip(kind, n, 0).expz(x, w), h.middle(torch.tensor(x)).numpy(), atol=1e-6)


@pytest.mark.parametrize('kind,n', ALL)
def test_noise_shrinks_the_outputs(kind, n):
    x, w = inputs(n, 200)
    size = [np.std(Chip(kind, n, s).expz(x, w), 0).mean() for s in (0, 1, 2, 4)]
    assert size == sorted(size, reverse=True)


def test_sampling():
    z = np.array([[-1., 0., .5, 1.]])
    s = np.concatenate([sample(z, 4096, np.random.default_rng(i)) for i in range(500)])
    assert np.allclose(s.mean(0), z, atol=.004) and np.allclose(s.std(0), np.sqrt((1 - z[0] ** 2) / 4096), atol=.002)


def test_noise_recipe_is_the_one_of_aer():
    """Same channels as NoiseModel.from_backend, for every gate that the circuits use."""
    noise = pytest.importorskip('qiskit_aer.noise')
    from qiskit.quantum_info import PTM
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    model = noise.NoiseModel.from_backend(FakeKingston())._local_quantum_errors
    swap = [4 * (i % 4) + i // 4 for i in range(16)]                      # Qiskit writes the last qubit first
    seen = 0
    for kind, n in ALL:
        c = load(kind, n)
        T1, T2 = np.array(c['T1']), np.array(c['T2'])
        for name, qs, *rest in c['ops']:
            if name == 'rz':
                continue
            R = PTM(model[name][tuple(c['physical'][q] for q in qs)]).data.real
            R = R[np.ix_(swap, swap)] if len(qs) == 2 else R
            assert np.allclose(R @ IDEAL[name], noisy_gate(name, *rest, T1[qs], T2[qs]), atol=1e-10), (name, qs)
            seen += 1
    assert seen > 200


def superop(G):
    from qiskit.quantum_info import SuperOp
    d = 2 if len(G) == 4 else 4
    P = PAULIS if d == 2 else np.array([np.kron(b, a) for a in PAULIS for b in PAULIS])                   # Qiskit order
    return SuperOp(sum(G[i, j] * np.outer(P[i].T.reshape(-1), P[j].T.reshape(-1).conj()) for i in range(d * d) for j in range(d * d)) / d)


@pytest.mark.parametrize('kind,n,scale', [('cz', 4, 1), ('cz', 4, 2), ('cnot', 4, 1), ('cnot', 4, 2), ('noent', 8, 1), ('cz', 8, 1), ('cnot', 8, 2), ('cz', 16, 2)])
def test_against_density_matrix(kind, n, scale):
    """Every output as a density matrix in Aer, gate by gate, on the qubits it depends on. At 16 qubits, 10 of the 16 outputs depend on
    at most 12 qubits and are checked. Readout errors are added by hand."""
    pytest.importorskip('qiskit_aer')
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    x, w = inputs(n, 1)
    chip = Chip(kind, n, scale)
    params = np.concatenate([x[0], w.reshape(-1)])
    got, checked = chip.expz(x, w)[0], 0
    for k, out in enumerate(chip.sets):
        read = [chip.c['measured'][j] for j in np.flatnonzero(out)]
        cone, steps = set(read), []
        for s in reversed([s for q in chip.before for s in q] + chip.after):
            if set(s[1]) & cone:
                cone |= set(s[1])
                steps.append(s)
        if len(cone) > 12:
            continue
        at = {q: i for i, q in enumerate(sorted(cone))}
        qc = QuantumCircuit(len(cone))
        for name, qs, G in reversed(steps):
            if name == 'rz':
                qc.rz(chip.angle(G, params), at[qs[0]])
            else:
                qc.append(superop(G).to_instruction(), [at[q] for q in qs])
        qc.save_probabilities([at[q] for q in read])
        p = AerSimulator(method='density_matrix').run(qc).result().data()['probabilities']
        bits = (np.arange(len(p))[:, None] >> np.arange(len(read))) & 1
        value = np.where(bits, -(1 - 2 * chip.p01[read]), 1 - 2 * chip.p10[read])                         # mean readout of each bit
        assert abs(got[k] - p @ value.prod(1)) < 1e-6
        checked += 1
    assert checked == (10 if n == 16 else n)
