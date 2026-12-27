"""Check every simulator, and its gradient, against PennyLane."""
import math

import pennylane as qml
import torch

from circuits import EntropyCircuit, EVICircuit, NDVICircuit, RealAmplitudes, RGBCircuit


def rgb(c, x):
    qml.AngleEmbedding(x, wires=range(6))
    for l in range(3):
        for q in range(6):
            qml.Rot(*c.rot[l, q], wires=q)
        if c.entangle:
            for q in range(6):
                qml.CRX(c.crx[l, q], wires=[q, (q + 1) % 6])
            for q in range(3):
                qml.CNOT([q, q + 3]); qml.RZ(c.zz[l, q], wires=q + 3); qml.CNOT([q, q + 3])
            qml.Toffoli([0, 1, 2])


def ndvi(c, x):
    for q in range(8):
        qml.Hadamard(q)
    if c.entangle:
        for q in range(7):
            qml.ISWAP([q, q + 1])
    for l in range(3):
        if c.entangle:
            qml.ISWAP([0, 7])
        qml.AngleEmbedding(x, wires=range(8))
        if c.entangle:
            qml.StronglyEntanglingLayers(c.sel[l:l + 1], wires=range(8))
        else:
            for q in range(8):
                qml.Rot(*c.sel[l, q], wires=q)
        qml.AngleEmbedding(x, wires=range(8))
        for q in range(8):
            qml.RY(c.ry[l, q], wires=q); qml.RZ(c.rz[l, q], wires=q)


def evi(c, x):
    for l in range(4):
        qml.AngleEmbedding(x, wires=range(4))
        for q in range(4):
            qml.RY(c.rot[l, q, 0], wires=q); qml.RX(c.rot[l, q, 1], wires=q); qml.RZ(c.rot[l, q, 2], wires=q)
        if c.entangle:
            g = c.cr[l]
            qml.CRX(g[0], wires=[0, 1]); qml.CRX(g[1], wires=[2, 3])
            qml.CRY(g[2], wires=[1, 2]); qml.CRY(g[3], wires=[3, 0])
            qml.CRZ(g[4], wires=[0, 2]); qml.CRZ(g[5], wires=[1, 3])
            qml.ISWAP([0, 3])


def entropy(c, x):
    qml.AngleEmbedding(x, wires=range(7))
    for l in range(3):
        for q in range(7):
            qml.Rot(*c.rot[l, q], wires=q)
        if c.entangle:
            for q in range(7):
                qml.CRY(c.cry[l, q], wires=[q, (q + 1) % 7])
            for q in range(7):
                qml.IsingZZ(c.zz[l], wires=[q, (q + 1) % 7])
        for q in range(7):
            qml.RY(c.ry[l, q], wires=q)


def real(c, x):
    qml.AngleEmbedding(x, wires=range(c.n))
    for q in range(c.n):
        qml.RY(c.w[0, q], wires=q)
    for w in c.w[1:]:
        for q in range(c.n - 1):
            qml.CNOT([q, q + 1])
        for q in range(c.n):
            qml.RY(w[q], wires=q)


def check(c, body, n):
    x = ((torch.rand(3, n) - 0.5) * 2 * math.pi).requires_grad_()
    v = torch.randn(3, n)

    @qml.qnode(qml.device('default.qubit', wires=n), interface='torch')
    def f(xi):
        body(c, xi)
        return [qml.expval(qml.PauliZ(q)) for q in range(n)]

    ref = torch.stack([torch.stack(f(xi)) for xi in x]).float()
    ours = c(x)
    assert torch.allclose(ours, ref, atol=1e-5), body.__name__
    ps = [x] + list(c.parameters())
    for a, b in zip(torch.autograd.grad((ours * v).sum(), ps), torch.autograd.grad((ref * v).sum(), ps)):
        assert torch.allclose(a, b.float(), atol=1e-4), body.__name__


if __name__ == '__main__':
    torch.manual_seed(0)
    counts = {}
    for ent in (True, False):
        for cls, body, n in ((RGBCircuit, rgb, 6), (NDVICircuit, ndvi, 8), (EVICircuit, evi, 4),
                             (EntropyCircuit, entropy, 7)):
            c = cls(ent)
            check(c, body, n)
            counts[body.__name__, ent] = sum(p.numel() for p in c.parameters())
    for n in (4, 6, 7, 8):
        check(RealAmplitudes(n), real, n)
    print(counts)
    assert 3 * counts['rgb', True] + counts['ndvi', True] + counts['evi', True] + counts['entropy', True] == 543
    print('ok')
