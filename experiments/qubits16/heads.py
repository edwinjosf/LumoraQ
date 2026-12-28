"""Heads compared in this study: 256 features -> w angles -> middle block -> 10 classes.

The two circuits are those of src/quantum.py (RY encoding, two layers of RX + entangling ring,
<Z> of every qubit). They are evaluated exactly but not by state vector, because two layers are
shallow enough for short formulas. test_heads.py checks values and gradients against src/quantum.py.
"""
import math

import torch
import torch.nn as nn

BLOCKS = ('cnot', 'cz', 'noent', 'matched', 'dense', 'none')
CIRCUITS = ('cnot', 'cz', 'noent')
ENCODINGS = {'unit': (1., 0.), 'half': (math.pi / 2, 0.), 'shift': (math.pi / 2, math.pi / 2)}


def cz_circuit(x, w):
    """<Z_k> = cos(w1) z_k + sin(w1) y_k z_(k-1) z_(k+1), with z, y the state of each qubit after layer one."""
    z, y = torch.cos(x) * torch.cos(w[0]), -torch.cos(x) * torch.sin(w[0])
    return torch.cos(w[1]) * z + torch.sin(w[1]) * y * z.roll(1, 1) * z.roll(-1, 1)


def noent_circuit(x, w):
    """The same rotations without the ring: a scaled cosine of each input."""
    return torch.cos(x) * torch.cos(w[0] + w[1])


def ring_support(n):
    """[k, q] is True if Z_k, pulled back through a CNOT ring, acts on qubit q."""
    s = torch.eye(n, dtype=torch.bool)
    for c in reversed(range(n)):
        s[:, c] ^= s[:, (c + 1) % n]
    return s


def cnot_circuit(x, w, support):
    """BasicEntanglerLayers with two layers.

    After the first CNOT ring, qubit q holds the running parity of qubits 0..q, so <Z_k> is a
    chain of 2x2x2x2 tensors. In the parity (Walsh) basis each link is diagonal and each
    observable only swaps entries, which leaves 4 numbers per link instead of 2^n amplitudes.
    """
    n = x.shape[1]
    X, Y, Z = torch.sin(x), -torch.cos(x) * torch.sin(w[0]), torch.cos(x) * torch.cos(w[0])
    off = torch.complex(Z, Y)
    lam = torch.stack([torch.complex(1 + X, 0 * X), off, off.conj(), torch.complex(1 - X, 0 * X)], -1)   # [B, n, st]
    ph = torch.complex(torch.cos(w[1]), torch.sin(w[1])) / 2
    first = support[:, 0]
    # qubit 0 closes the ring: its observable is a sum of two parity characters
    chars = torch.where(first[:, None], torch.tensor([2, 1]), torch.tensor([0, 3]))        # [k, 2]
    coef = torch.where(first[:, None], torch.stack([ph[0], ph[0].conj()]), torch.full((2,), .5, dtype=ph.dtype))
    st = torch.arange(4)
    V = lam[:, 0][:, st[None, None] ^ chars[:, :, None]]                   # [B, k, 2, st]
    for q in range(1, n):
        V = V * lam[:, q, None, None]
        a = V.flip(-1)                                                     # (s+1, t+1)
        b = V[..., [2, 3, 0, 1]] * ph[q] + V[..., [1, 0, 3, 2]] * ph[q].conj()
        V = torch.where(support[None, :, q, None, None], b, (V + a) / 2)
    out = V.gather(-1, chars[None, :, :, None].expand(len(x), -1, -1, -1))[..., 0]
    return (out * coef).sum(-1).real


class Head(nn.Module):
    def __init__(self, block, width, encoding='half', init='uniform', n_classes=10):
        super().__init__()
        self.block, (self.scale, self.offset) = block, ENCODINGS[encoding]
        # pre and post come first, so all blocks start from the same ones at a given seed
        self.pre = nn.Sequential(nn.Linear(256, width), nn.BatchNorm1d(width), nn.Tanh())
        self.post = nn.Linear(width, n_classes)
        if block in CIRCUITS:
            self.w = nn.Parameter(torch.rand(2, width) * 2 * math.pi if init == 'uniform' else torch.randn(2, width) * .1)
        elif block == 'matched':                       # 2 weights per unit, like the circuits
            self.w = nn.Parameter(torch.stack([torch.ones(width), torch.zeros(width)]) + torch.randn(2, width) * .1)
        elif block == 'dense':                         # the classical head of the 4-class study
            self.mid = nn.Linear(width, width)
        self.register_buffer('support', ring_support(width), persistent=False)

    def middle(self, x):
        if self.block == 'cnot':
            return cnot_circuit(x, self.w, self.support)
        if self.block == 'cz':
            return cz_circuit(x, self.w)
        if self.block == 'noent':
            return noent_circuit(x, self.w)
        if self.block == 'matched':                    # each unit mixes with its neighbour
            return torch.tanh(self.w[0] * x + self.w[1] * x.roll(-1, 1))
        return torch.tanh(self.mid(x)) if self.block == 'dense' else x

    def forward(self, f):
        return self.post(self.middle(self.pre(f) * self.scale + self.offset))

    def middle_weights(self):
        return sum(p.numel() for n, p in self.named_parameters() if n.split('.')[0] in ('w', 'mid'))
