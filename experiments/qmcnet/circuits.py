"""Exact, batched torch simulators of the four QMC-Net EuroSAT circuits (arXiv 2604.11817, Fig. 3).

Gate order follows the figure; AngleEmbedding uses the PennyLane default (RX). With one shared RZZ angle per
layer in the entropy circuit, the trainable angles add up to the 543 the paper reports:
3 x 81 (R, G, B) + 120 (NDVI) + 72 (EVI) + 108 (entropy).

Each class maps angles x (N, qubits) to <Z> on every qubit (N, qubits). `entangle=False` drops every
multi-qubit gate, which leaves independent one-qubit rotations. test_circuits.py checks all of this
against PennyLane. Except in the NDVI circuit, data-independent gates are first multiplied into one matrix, so a pass costs a few small
matrix products. Wire 0 is the most significant bit.
"""
import ctypes
import math
import os
import subprocess

import torch
import torch.nn as nn

C = torch.complex64
H1 = torch.tensor([[1, 1], [1, -1]], dtype=C) / math.sqrt(2)
X1 = torch.tensor([[0, 1], [1, 0]], dtype=C)
ISWAP = torch.tensor([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=C)


def rx(t):
    c, s = torch.cos(t / 2) + 0j, -1j * torch.sin(t / 2)
    return torch.stack([torch.stack([c, s], -1), torch.stack([s, c], -1)], -2)


def ry(t):
    c, s = torch.cos(t / 2) + 0j, torch.sin(t / 2) + 0j
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def rz(t):
    e = torch.exp(-0.5j * t)
    z = torch.zeros_like(e)
    return torch.stack([torch.stack([e, z], -1), torch.stack([z, e.conj()], -1)], -2)


def rot(w):
    return rz(w[..., 2]) @ ry(w[..., 1]) @ rz(w[..., 0])


def kron_all(ms):
    out = ms[0]
    for m in ms[1:]:
        out = torch.kron(out, m)
    return out


def apply(M, U, wires, n):
    """Gate U (2^k x 2^k) on `wires`, applied to the rows of M (2^n x anything)."""
    k = len(wires)
    T = M.reshape([2] * n + [-1])
    T = torch.tensordot(U.reshape([2] * (2 * k)), T, dims=(list(range(k, 2 * k)), list(wires)))
    return torch.movedim(T, list(range(k)), list(wires)).reshape(2 ** n, -1)


def controlled(U):
    d = U.shape[0]
    top = torch.cat([torch.eye(d, dtype=C), torch.zeros(d, d, dtype=C)], 1)
    return torch.cat([top, torch.cat([torch.zeros(d, d, dtype=C), U], 1)], 0)


def z_signs(n):
    bits = (torch.arange(2 ** n)[:, None] >> (n - 1 - torch.arange(n))) & 1
    return (1 - 2 * bits).float()


def angles(*shape):
    return nn.Parameter(torch.rand(*shape) * 2 * math.pi)       # PennyLane TorchLayer default


class SingleUpload(nn.Module):
    """RX embedding once, then a data-independent unitary: a real product state times one matrix."""

    entangle = True

    def __init__(self, n):
        super().__init__()
        self.n = n
        zs = z_signs(n)
        self.register_buffer('zs', zs)
        self.register_buffer('phase', (-1j) ** ((1 - zs) / 2).sum(1).to(C))

    def forward(self, x):
        if not self.entangle:
            return one_qubit_chain([self.one_qubit()], x)
        c, s = torch.cos(x / 2), torch.sin(x / 2)
        r = torch.stack([c[:, 0], s[:, 0]], 1)
        for q in range(1, self.n):
            r = (r.unsqueeze(2) * torch.stack([c[:, q], s[:, q]], 1).unsqueeze(1)).flatten(1)
        U = self.unitary() * self.phase                         # RX|0> = cos|0> - i sin|1>
        return ((r @ U.real.T) ** 2 + (r @ U.imag.T) ** 2) @ self.zs


class RGBCircuit(SingleUpload):
    def __init__(self, entangle=True):
        super().__init__(6)
        self.entangle = entangle
        self.rot = angles(3, 6, 3)
        if entangle:
            self.crx, self.zz = angles(3, 6), angles(3, 3)

    def one_qubit(self):
        r = rot(self.rot)
        return r[2] @ r[1] @ r[0]

    def unitary(self):
        M = torch.eye(64, dtype=C)
        cnot, ccx = controlled(X1), controlled(controlled(X1))
        for l in range(3):
            M = kron_all(list(rot(self.rot[l]))) @ M
            for q in range(6):
                M = apply(M, controlled(rx(self.crx[l, q])), (q, (q + 1) % 6), 6)
            for q in range(3):
                M = apply(M, cnot, (q, q + 3), 6)
                M = apply(M, rz(self.zz[l, q]), (q + 3,), 6)
                M = apply(M, cnot, (q, q + 3), 6)
            M = apply(M, ccx, (0, 1, 2), 6)
        return M


class EntropyCircuit(SingleUpload):
    def __init__(self, entangle=True):
        super().__init__(7)
        self.entangle = entangle
        self.rot, self.ry = angles(3, 7, 3), angles(3, 7)
        if entangle:
            self.cry, self.zz = angles(3, 7), angles(3)
        zs = self.zs
        self.register_buffer('ring', sum(zs[:, q] * zs[:, (q + 1) % 7] for q in range(7)))

    def one_qubit(self):
        r = ry(self.ry) @ rot(self.rot)
        return r[2] @ r[1] @ r[0]

    def unitary(self):
        M = torch.eye(128, dtype=C)
        for l in range(3):
            M = kron_all(list(rot(self.rot[l]))) @ M
            for q in range(7):
                M = apply(M, controlled(ry(self.cry[l, q])), (q, (q + 1) % 7), 7)
            M = torch.exp(-0.5j * self.zz[l] * self.ring)[:, None] * M
            M = kron_all(list(ry(self.ry[l]))) @ M
        return M


class EVICircuit(nn.Module):
    """Four layers, data re-uploaded in each. RX embeddings are diagonal in the Hadamard frame."""

    def __init__(self, entangle=True):
        super().__init__()
        self.entangle = entangle
        self.rot = angles(4, 4, 3)                              # RY, RX, RZ on every qubit
        if entangle:
            self.cr = angles(4, 6)
        self.register_buffer('zs', z_signs(4))
        self.register_buffer('h', kron_all([H1] * 4))

    def layer(self, l):
        M, g = kron_all(list(self.one_qubit(l))), self.cr[l]
        for U, wires in [(rx(g[0]), (0, 1)), (rx(g[1]), (2, 3)), (ry(g[2]), (1, 2)), (ry(g[3]), (3, 0)),
                         (rz(g[4]), (0, 2)), (rz(g[5]), (1, 3))]:
            M = apply(M, controlled(U), wires, 4)
        return apply(M, ISWAP, (0, 3), 4)

    def one_qubit(self, l):
        w = self.rot[l]
        return rz(w[:, 2]) @ rx(w[:, 1]) @ ry(w[:, 0])

    def forward(self, x):
        if not self.entangle:
            return one_qubit_chain([self.one_qubit(l) for l in range(4)], x)
        t = -0.5 * (x @ self.zs.T)
        ph = torch.complex(torch.cos(t), torch.sin(t))
        psi = ph * self.h[:, 0]
        for l in range(4):
            U = self.layer(l) @ self.h
            if l < 3:
                psi = (psi @ (self.h @ U).T) * ph
            else:
                psi = psi @ U.T
        return (psi.real ** 2 + psi.imag ** 2) @ self.zs


class _FastNDVI(torch.autograd.Function):
    """ndvi_fast.cpp as a torch function of the inputs and the six rows of one-qubit gates."""

    @staticmethod
    def forward(ctx, x, g, psi0):
        x, g = x.contiguous(), g.contiguous()
        z = torch.empty_like(x)
        fin = torch.empty((len(x) + 15) // 16, 256 * 2 * 16)
        LIB.ndvi_forward(len(x), ptr(x), ptr(g), ptr(psi0), ptr(z), ptr(fin))
        ctx.save_for_backward(x, g, fin)
        return z

    @staticmethod
    def backward(ctx, v):
        x, g, fin = ctx.saved_tensors
        gx, gg = torch.empty_like(x), torch.empty_like(g)
        LIB.ndvi_backward(len(x), ptr(x), ptr(g), ptr(fin), ptr(v.contiguous()), ptr(gx), ptr(gg))
        return gx, gg, None


def ptr(t):
    return ctypes.c_void_p(t.data_ptr())


def load_lib():
    here = os.path.dirname(os.path.abspath(__file__))
    so, src = os.path.join(here, 'libndvi.so'), os.path.join(here, 'ndvi_fast.cpp')
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run(['g++', '-O3', '-march=native', '-ffast-math', '-shared', '-fPIC', src, '-o', so], check=True)
    return ctypes.CDLL(so)


LIB = load_lib()


class NDVICircuit(nn.Module):
    """H and an ISWAP chain, then three layers of ISWAP(0,7), embedding, one StronglyEntanglingLayer,
    embedding, RY, RZ. Simulated by ndvi_fast.cpp."""

    def __init__(self, entangle=True):
        super().__init__()
        self.entangle = entangle
        self.sel, self.ry, self.rz = angles(3, 8, 3), angles(3, 8), angles(3, 8)
        psi = torch.zeros(256, 1, dtype=C)
        psi[0] = 1
        for q in range(8):
            psi = apply(psi, H1, (q,), 8)
        for q in range(7):
            psi = apply(psi, ISWAP, (q, q + 1), 8)
        psi = apply(psi, ISWAP, (0, 7), 8)                      # first gate of layer 1
        self.register_buffer('psi0', psi.flatten().contiguous())

    def forward(self, x):
        g1, g2 = rot(self.sel), rz(self.rz) @ ry(self.ry)       # (3, 8, 2, 2) each
        if self.entangle:
            return _FastNDVI.apply(x, torch.stack([g1, g2], 1), self.psi0)
        return one_qubit_chain([g[l] for l in range(3) for g in (g1, g2)], x, start=H1[:, 0])


def one_qubit_chain(gates, x, start=torch.tensor([1, 0], dtype=C)):
    """<Z> of independent qubits: RX(x) before each fixed gate. gates: list of (qubits, 2, 2)."""
    c, s = torch.cos(x / 2), torch.sin(x / 2)
    a, b = start[0].expand_as(c), start[1].expand_as(c)
    for g in gates:
        a, b = c * a - 1j * s * b, c * b - 1j * s * a
        a, b = g[:, 0, 0] * a + g[:, 0, 1] * b, g[:, 1, 0] * a + g[:, 1, 1] * b
    return a.real ** 2 + a.imag ** 2 - b.real ** 2 - b.imag ** 2


class RealAmplitudes(SingleUpload):
    """Same generic ansatz for every band: RX embedding, RY layers with a linear CNOT chain between them."""

    def __init__(self, n, layers=3):
        super().__init__(n)
        self.w = angles(layers + 1, n)

    def unitary(self):
        M = kron_all(list(ry(self.w[0])))
        cnot = controlled(X1)
        for w in self.w[1:]:
            for q in range(self.n - 1):
                M = apply(M, cnot, (q, q + 1), self.n)
            M = kron_all(list(ry(w))) @ M
        return M
