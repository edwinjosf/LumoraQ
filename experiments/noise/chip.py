"""Exact <Z> values of the trained circuits on a noisy chip, for thousands of images at once.

A density matrix of 16 qubits does not fit in memory. But the image only enters through the first few gates of each qubit, before any
two-qubit gate, so the calculation splits in two:
  1. forwards, for every image: the state of each qubit up to its first two-qubit gate (one qubit at a time);
  2. backwards, once per trained circuit: the measured values, as sums of Pauli products, back through the rest of the circuit.
test_noise.py checks the result against density matrices from Qiskit Aer.

Noise, from the chip's calibration data: T1 and T2 decay during every gate and every wait, a depolarising error that brings each gate to
its reported error rate (the recipe of Qiskit Aer), and wrong readouts. `scale` multiplies all error rates.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAULIS = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)
GATES = {'sx': np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2, 'x': PAULIS[1], 'cz': np.diag([1, 1, 1, -1]).astype(complex)}


def transfer(U):
    """Pauli transfer matrix R[i, j] = tr(P_i U P_j U+) / d."""
    P = PAULIS if len(U) == 2 else np.array([np.kron(a, b) for a in PAULIS for b in PAULIS])
    return np.einsum('iab,bc,jcd,ad->ij', P, U, P, U.conj(), optimize=True).real / len(U)


IDEAL = {k: transfer(U) for k, U in GATES.items()}


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.]])


def decay(t, T1, T2):
    a, b = np.exp(-t / T1), np.exp(-t / T2)
    return np.array([[1, 0, 0, 0], [0, b, 0, 0], [0, 0, b, 0], [1 - a, 0, 0, a]])


def noisy_gate(name, t, error, T1, T2):
    """The gate, then as much depolarising as is needed to reach the reported average error, then decay."""
    D = decay(t, T1[0], T2[0])
    if name == 'cz':
        D = np.kron(D, decay(t, T1[1], T2[1]))
    d = 4 if name == 'cz' else 2
    keep = ((1 - error * (d + 1) / d) * d * d - 1) / (np.trace(D) - 1)
    keep = min(1., max(-1 / (d * d - 1), keep))
    return D @ np.diag([1.] + [keep] * (d * d - 1)) @ IDEAL[name]


def load(kind, n):
    for c in json.load(open(os.path.join(HERE, 'results', 'circuits.json')))['circuits']:
        if (c['kind'], c['n']) == (kind, n):
            return c


def parity_sets(kind, n):
    """Which measured bits are multiplied to give each output: one each, or the pulled-back CNOT ring."""
    s = np.eye(n, dtype=bool)
    if kind == 'cnot':
        for c in reversed(range(n)):
            s[:, c] ^= s[:, (c + 1) % n]
    return s


class Chip:
    def __init__(self, kind, n, scale=1.):
        """scale 0 is a perfect chip."""
        self.c, self.n, self.scale, self.sets = load(kind, n), n, scale, parity_sets(kind, n)
        c, m = self.c, len(self.c['T1'])
        T1, T2 = np.array(c['T1']), np.array(c['T2'])
        # start times, each gate as late as possible; all qubits are measured together
        free, steps = np.zeros(m), []
        for name, qs, *rest in reversed(c['ops']):
            if name == 'rz':
                steps.append(('rz', qs, rest[0]))
                continue
            t = max(free[q] for q in qs)
            if scale:
                steps += [('wait', [q], decay((t - free[q]) * scale, T1[q], T2[q])) for q in qs if t - free[q] > 1e-12]
                G = noisy_gate(name, rest[0] * scale, rest[1] * scale, T1[qs], T2[qs])
            else:
                G = IDEAL[name]
            steps.append((name, qs, G))
            for q in qs:
                free[q] = t + rest[0]
        self.duration = free.max()
        steps.reverse()
        # everything on a qubit before its first two-qubit gate goes forwards, the rest backwards
        self.before, self.after, joined = [[] for _ in range(m)], [], set()
        for s in steps:
            if s[0] == 'cz':
                joined |= set(s[1])
            (self.after if set(s[1]) & joined else self.before[s[1][0]]).append(s)
        self.p10, self.p01 = (np.minimum(.5, scale * np.array(c[k])) for k in ('p10', 'p01'))

    @staticmethod
    def angle(a, params):
        return a[0] + (a[2] * params[a[1]] if a[1] is not None else 0.)

    def observables(self, w):
        """The n measured values pulled back to the split: (output index, Pauli of each qubit, coefficient)."""
        m, n = len(self.before), self.n
        shift = 2 * np.arange(m, dtype=np.int64)
        keys, coef = [], []
        for k in range(n):
            ks, cs = np.array([k << (2 * m)], dtype=np.int64), np.ones(1)
            for j in np.flatnonzero(self.sets[k]):                       # readout: Z -> a + b Z
                q = self.c['measured'][j]
                a, b = self.p01[q] - self.p10[q], 1 - self.p01[q] - self.p10[q]
                ks, cs = np.concatenate([ks, ks | (3 << shift[q])]), np.concatenate([cs * a, cs * b])
            keys.append(ks), coef.append(cs)
        keys, coef = np.concatenate(keys), np.concatenate(coef)
        params = np.concatenate([np.full(n, np.nan), np.asarray(w, float).reshape(-1)])
        for name, qs, G in reversed(self.after):
            if name == 'rz':
                G = rz(self.angle(G, params))
            if len(qs) == 2:
                a, b = shift[qs[0]], shift[qs[1]]
                digit, rest = ((keys >> a) & 3) * 4 + ((keys >> b) & 3), keys & ~((3 << a) | (3 << b))
                new = [(j >> 2 << a) | ((j & 3) << b) for j in range(16)]
            else:
                a = shift[qs[0]]
                digit, rest, new = (keys >> a) & 3, keys & ~(3 << a), [j << a for j in range(4)]
            ks, cs = [], []
            for j in range(len(G)):                                      # E+(P_i) = sum_j G[i, j] P_j
                g = G[digit, j]
                on = np.abs(g) > 1e-15
                if on.any():
                    ks.append(rest[on] | new[j]), cs.append(coef[on] * g[on])
            keys, inv = np.unique(np.concatenate(ks), return_inverse=True)
            coef = np.bincount(inv, np.concatenate(cs))
            on = np.abs(coef) > 1e-12
            keys, coef = keys[on], coef[on]
        return keys >> (2 * m), (keys[:, None] >> shift) & 3, coef

    def qubit_states(self, x, w):
        """[images, qubits, 4]: 1, <X>, <Y>, <Z> of each qubit at the split."""
        N, m = len(x), len(self.before)
        params = np.concatenate([np.zeros(self.n), np.asarray(w, float).reshape(-1)])
        out = np.zeros((m, N, 4))
        out[:, :, 0] = out[:, :, 3] = 1                                  # every qubit starts in |0>
        for q, steps in enumerate(self.before):
            for name, _, G in steps:
                if name != 'rz':
                    out[q] = out[q] @ G.T
                    continue
                a, i, b = G
                t = a + b * x[:, i] if i is not None and i < self.n else np.full(N, self.angle(G, params))
                X, Y = out[q, :, 1].copy(), out[q, :, 2].copy()
                out[q, :, 1], out[q, :, 2] = np.cos(t) * X - np.sin(t) * Y, np.sin(t) * X + np.cos(t) * Y
        return out

    def expz(self, x, w):
        """<Z> of every output for angles x [images, n] and circuit weights w [2, n]."""
        x = np.asarray(x, float)
        k, P, c = self.observables(w)
        S = self.qubit_states(x, w)
        busy = np.flatnonzero(P.any(0))
        halves = []                                                      # products over each half of the qubits, once per distinct pattern
        for part in (busy[:len(busy) // 2], busy[len(busy) // 2:]):
            patterns, index = np.unique(P[:, part], axis=0, return_inverse=True)
            v = np.ones((len(x), len(patterns)))
            for i, q in enumerate(part):
                v *= S[q][:, patterns[:, i]]
            halves.append((v, index.reshape(-1)))
        (A, ia), (B, ib) = halves
        out = np.empty((len(x), self.n))
        for j in range(self.n):
            on = k == j
            C = np.zeros((A.shape[1], B.shape[1]))
            C[ia[on], ib[on]] = c[on]
            out[:, j] = ((A @ C) * B).sum(1)
        return out


def sample(z, shots, rng):
    """Estimates of <Z> from a finite number of shots, each output drawn separately."""
    return 2 * rng.binomial(shots, np.clip((1 + z) / 2, 0, 1)) / shots - 1
