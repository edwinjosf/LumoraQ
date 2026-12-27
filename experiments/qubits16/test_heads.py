"""Check the circuit formulas, and their gradients, against the PennyLane circuit in src/quantum.py."""
import math
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', '..')]
from heads import BLOCKS, CIRCUITS, Head  # noqa: E402
from src.quantum import make_quantum_layer  # noqa: E402


@pytest.mark.parametrize('n', [4, 8, 16])
@pytest.mark.parametrize('block', ['cnot', 'cz'])
def test_formula_matches_pennylane(n, block):
    torch.manual_seed(n)
    layer, head = make_quantum_layer(n, 2, block).double(), Head(block, n).double()
    x = (torch.rand(3, n, dtype=torch.float64) * 2 * math.pi - 1).requires_grad_()
    w = torch.rand(2, n, dtype=torch.float64) * 2 * math.pi
    c = torch.randn(3, n, dtype=torch.float64)
    res = []
    for module, param in ((layer, layer.weights), (head.middle, head.w)):
        param.data = w.clone()
        z = module(x)
        res.append((z, *torch.autograd.grad((z.double() * c).sum(), (x, param))))
    for a, b in zip(*res):
        assert torch.allclose(a.double(), b.double(), atol=1e-6)


def test_noent_is_the_circuit_without_its_ring():
    import pennylane as qml
    x, w = torch.rand(5) * 6, torch.rand(2, 5) * 6

    @qml.qnode(qml.device('default.qubit', wires=5), interface='torch')
    def f():
        qml.AngleEmbedding(x, wires=range(5), rotation='Y')
        for layer in w:
            qml.AngleEmbedding(layer, wires=range(5), rotation='X')
        return [qml.expval(qml.PauliZ(i)) for i in range(5)]
    h = Head('noent', 5); h.w.data = w
    assert torch.allclose(h.middle(x[None])[0].double(), torch.stack(f()).double(), atol=1e-6)


@pytest.mark.parametrize('width', [4, 8, 16])
def test_weights_and_shared_start(width):
    heads = {}
    for b in BLOCKS:
        torch.manual_seed(1); heads[b] = Head(b, width)
    for b in (*CIRCUITS, 'matched'):
        assert heads[b].middle_weights() == 2 * width
    assert heads['dense'].middle_weights() == width * (width + 1) and heads['none'].middle_weights() == 0
    for h in heads.values():
        assert torch.equal(h.pre[0].weight, heads['none'].pre[0].weight) and torch.equal(h.post.weight, heads['none'].post.weight)
