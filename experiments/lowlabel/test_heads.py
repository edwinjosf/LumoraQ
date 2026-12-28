"""Checks: circuits agree with PennyLane; batched training equals training one model at a time."""
import math

import pennylane as qml
import torch

from heads import CIRCUITS, HEADS, Circuit, train_heads


def reference(kind, n, x, w):
    dev = qml.device('default.qubit', wires=n)

    @qml.qnode(dev, interface='torch')
    def circ():
        if kind == 'reup':
            for l in range(w.shape[0]):
                qml.AngleEmbedding(x, wires=range(n), rotation='Y')
                qml.StronglyEntanglingLayers(w[l:l + 1], wires=range(n))
        else:
            qml.AngleEmbedding(x, wires=range(n), rotation='Y')
            if kind == 'ry':
                for l in range(w.shape[0]):
                    for q in range(n):
                        qml.RY(w[l, q], wires=q)
                    for q in range(n):
                        qml.CNOT(wires=[q, (q + 1) % n])
            elif kind == 'strong':
                qml.StronglyEntanglingLayers(w, wires=range(n))
            elif kind == 'basic':
                qml.BasicEntanglerLayers(w, wires=range(n))
            else:
                for l in range(w.shape[0]):
                    for q in range(n):
                        qml.Rot(*w[l, q], wires=q)
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]
    return torch.stack(circ()).float()


def test_circuits():
    torch.manual_seed(0)
    for name, (n, layers, kind) in {**CIRCUITS, 'ry8': (8, 2, 'ry'), 'ry4': (4, 2, 'ry')}.items():
        c = Circuit(n, layers, kind)
        x = (torch.rand(2, 3, n) - 0.5) * math.pi
        w = torch.rand(2, *c.shape) * 2 * math.pi
        z = c(x, w)
        for m in range(2):
            for b in range(3):
                assert torch.allclose(z[m, b], reference(kind, n, x[m, b], w[m]), atol=2e-5), name


def test_batching():
    torch.manual_seed(1)
    F, y = torch.randn(200, 2048), torch.randint(0, 10, (200,))
    idx = torch.stack([torch.randperm(200)[:70] for _ in range(3)])
    lr, wd = torch.tensor([1e-3, 3e-3, 1e-2]), torch.tensor([0.0, 0.1, 0.01])
    mult = torch.tensor([1.0, 10.0, 3.0])
    for kind in HEADS:
        kw = dict(epochs=2, bs=32)
        a = train_heads(kind, F, y, idx, [1, 2, 3], lr, wd, mult, **kw).forward(F)
        b = train_heads(kind, F, y, idx[1:2], [2], lr[1:2], wd[1:2], mult[1:2], **kw).forward(F)
        assert torch.allclose(a[1], b[0], atol=1e-2), kind


if __name__ == '__main__':
    test_circuits()
    test_batching()
    print('ok')
