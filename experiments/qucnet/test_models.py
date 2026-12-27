"""Checks: weight counts, circuit against a gate-by-gate simulation, fast batch norm against PyTorch."""
import math

import torch

from models import HEADS, Circuits, Net


def slow_circuit(x, t):
    psi = torch.zeros(16, dtype=torch.complex128); psi[0] = 1

    def one(psi, g, q):
        return torch.einsum('ab,ibj->iaj', g, psi.view(2 ** q, 2, -1)).reshape(16)

    def cx(psi, a):
        p = psi.view(2 ** a, 2, 2, -1).clone()
        p[:, 1] = p[:, 1].flip(1)
        return p.reshape(16)

    def R(axis, v):
        P = {'x': [[0, 1], [1, 0]], 'y': [[0, -1j], [1j, 0]], 'z': [[1, 0], [0, -1]]}[axis]
        return torch.matrix_exp(-.5j * v * torch.tensor(P, dtype=torch.complex128))
    H = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex128) / math.sqrt(2)
    for q in range(4): psi = one(one(psi, H, q), R('z', x[q]), q)
    for q in range(4): psi = one(psi, R('x', t[q]), q)
    for q in range(3): psi = cx(psi, q)
    for q in range(4): psi = one(psi, R('x', t[4 + q]), q)
    for q in range(3): psi = cx(psi, q)
    for q in range(4): psi = one(one(psi, R('x', t[8 + 2 * q]), q), R('y', t[9 + 2 * q]), q)
    return psi.abs() ** 2


def test_counts():
    n = {h: sum(p.numel() for p in Net(h).parameters()) for h in HEADS}
    assert {n[h] for h in ('qucnet', 'noent', 'coins', 'trig', 'rect')} == {78106}     # poster: QuCNet, ten classes
    assert n['tile'] == n['grid'] == 78042                          # poster: the same network without circuits


def test_circuit():
    torch.manual_seed(0)
    c, x = Circuits(), 6 * torch.rand(3, 64) - 3
    out = c(x).view(3, 16, 16)
    for i in range(3):
        for r in range(16):
            assert torch.allclose(out[i, r].double(), slow_circuit(x[i, 4 * r:4 * r + 4].double(), c.theta[r % 4].detach().double()), atol=1e-5)


def test_fast_bn():
    from models import ConvBN
    for slope, pool in ((.01, 2), (1., 1), (1., 2)):
        torch.manual_seed(1)
        m = ConvBN(16, 32, 3, slope, pool)
        with torch.no_grad():
            m.bn.weight.uniform_(.5, 2); m.bn.bias.normal_()
        x = torch.randn(8, 16, 16, 16).to(memory_format=torch.channels_last)
        w = torch.randn(8, 32, 16 // pool, 16 // pool)
        res = []
        for fast in (True, False):
            m.zero_grad(); m.bn.reset_running_stats()
            if fast:
                y = m(x); (y * w).sum().backward()
            else:                                                   # same bfloat16 convolution, PyTorch batch norm
                with torch.autocast('cpu', torch.bfloat16):
                    z = m.conv(x)
                z = torch.nn.functional.leaky_relu(m.bn(z.float()), slope)
                y = torch.nn.functional.avg_pool2d(z, pool); (y * w).sum().backward()
            res.append([y.detach(), m.bn.running_mean.clone(), m.bn.running_var.clone()] + [p.grad.clone() for p in m.parameters()])
        names = ['out', 'mean', 'var'] + [k for k, _ in m.named_parameters()]
        for k, a, b in zip(names, *res):
            if k == 'conv.bias':                                    # zero in exact arithmetic, because batch norm follows
                continue
            assert (a - b).norm() < 1e-2 * b.norm() + 1e-4, (a - b).norm() / b.norm()
