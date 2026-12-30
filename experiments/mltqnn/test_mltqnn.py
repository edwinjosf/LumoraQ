import numpy as np
import torch
import torch.nn.functional as F

import circuit
import data
from model import BLOCKS, Net, Pool
from train import losses

H = np.array([[1, 1], [1, -1]]) / 2 ** .5


def rot(axis, t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return {'x': np.array([[c, -1j * s], [-1j * s, c]]), 'y': np.array([[c, -s], [s, c]], complex), 'z': np.diag([np.exp(-.5j * t), np.exp(.5j * t)])}[axis]


def gate_by_gate(x, conv, loc, entangling=True):
    """All 12 qubits, one gate after another, in the order in which the paper's code adds them."""
    n = 12
    psi = np.zeros([2] * n, complex); psi[(0,) * n] = 1

    def gate(U, q, controls=()):
        idx = [slice(None)] * n
        for c, v in controls:
            idx[c] = v
        ax = q - sum(c < q for c, _ in controls)
        psi[tuple(idx)] = np.moveaxis(np.tensordot(U, psi[tuple(idx)], (1, ax)), 0, ax)

    def three(p, q, controls=()):
        for a, t in zip('xyz', p):
            gate(rot(a, t), q, controls)

    def cz(a, b):
        idx = [slice(None)] * n; idx[a] = idx[b] = 1
        psi[tuple(idx)] *= -1

    def convolution(xq, yq, target, readout, p):
        for k in (0, 1):
            for l, (yb, xb) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
                three(p[12 * k + 3 * l:][:3], readout, [(yq, yb), (xq, xb), (target, 1), (9, k)])

    for q in range(6):
        gate(H, q)
    for i in range(8):
        for j in range(8):
            where = list(zip((5, 4, 3, 2, 1, 0), [int(b) for b in f'{i:03b}{j:03b}']))
            for t in range(3):
                three(x[i, j, 3 * t:3 * t + 3], 6 + t, where)
            if entangling:
                cz(6, 7); cz(7, 8); cz(8, 6)
    gate(H, 9)
    for j in range(3):
        p, c = loc[18 * j:], conv[48 * j:]
        three(p[0:3], 3); three(p[3:6], 0)
        if entangling:
            convolution(3, 0, 6 + j, 10, c[:24])
        three(p[6:9], 4); three(p[9:12], 1)
        if entangling:
            convolution(4, 1, 10, 11, c[24:48])
        three(p[12:15], 5); three(p[15:18], 2)
    for q in (2, 5, 6, 7, 8, 9, 11):
        gate(H, q)
    prob, out = abs(psi) ** 2, []
    for l1, l2 in ((0, 0), (1, 0), (0, 1), (1, 1)):
        for k in (0, 1):
            for e3 in (1, 0):
                for e2 in (1, 0):
                    for e1 in (1, 0):
                        idx = [slice(None)] * n
                        for q, v in ((2, l1), (5, l2), (11, 1), (9, k), (6, e1), (7, e2), (8, e3)):
                            idx[q] = v
                        out.append(128 * prob[tuple(idx)].sum())
    return np.array(out)


def inputs(seed):
    rng = np.random.default_rng(seed)
    return 2 * rng.normal(size=(8, 8, 9)), rng.uniform(0, 2 * np.pi, 144), rng.uniform(0, 2 * np.pi, 54)


def test_circuit_equals_gate_by_gate():
    t = lambda v: torch.tensor(v, dtype=torch.float32)
    for seed in range(3):
        for entangling in (True, False):
            x, conv, loc = inputs(seed)
            y = circuit.features(t(x)[None], t(conv), t(loc), entangling)[0].numpy()
            assert abs(y - gate_by_gate(x, conv, loc, entangling)).max() < 5e-6


def test_circuit_gradient():
    x, conv, loc = (torch.tensor(v, dtype=torch.float32) for v in inputs(5))
    w = torch.linspace(-1, 1, 64)
    for p in (conv, loc):
        p.requires_grad_()
        g = torch.autograd.grad(circuit.features(x[None], conv, loc)[0] @ w, p)[0]
        for i in (0, 17, len(p) - 1):
            with torch.no_grad():
                old, v = p[i].item(), []
                for d in (.01, -.01):
                    p[i] = old + d; v.append((circuit.features(x[None], conv, loc)[0] @ w).item())
                p[i] = old
            assert abs((v[0] - v[1]) / .02 - g[i].item()) < 5e-3
        p.requires_grad_(False)


def test_pooling():
    x = torch.randn(16, 8, 8, 5).round(decimals=1)                    # rounded, so there are ties
    assert torch.equal(Pool.apply(x), F.max_pool2d(x.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1))
    assert torch.autograd.gradcheck(Pool.apply, torch.randn(2, 4, 4, 2, dtype=torch.float64, requires_grad=True))


def test_sizes():
    want = {'quantum': (198, 3615), 'narrow': (218, 3635), 'separable': (205, 3622), 'factorised': (192, 3609), 'wide': (925, 4342),
            'nothing': (0, 3277), 'cosine': (0, 3457), 'no_entangling': (54, 3471), 'untrained': (0, 3417)}
    assert {b: Net(b).count() for b in BLOCKS} == want


def reference(net, x):
    """The shared layers with PyTorch's own layers, pictures as [B, 3, 64, 64]. Returns the nine numbers per part and the rebuilt picture."""
    conv = lambda l, h, i, o: F.max_pool2d(F.conv2d(F.pad(h, (0, 1, 0, 1)), l.weight.reshape(o, 2, 2, i).permute(0, 3, 1, 2), l.bias), 2).relu()
    up = lambda u, h, i: F.conv_transpose2d(h, u.l.weight.reshape(2, 2, u.o, i).permute(3, 2, 0, 1), u.b, stride=2)
    B = len(x)
    p = x.unfold(2, 8, 8).unfold(3, 8, 8).permute(0, 2, 3, 1, 4, 5).reshape(-1, 3, 8, 8)
    z = net.code(conv(net.e2.l, conv(net.e1.l, p, 3, 12), 12, 16).permute(0, 2, 3, 1).flatten(1))
    r = up(net.d2, up(net.d1, net.d0(z).relu().reshape(-1, 2, 2, 16).permute(0, 3, 1, 2), 16).relu(), 12).sigmoid()
    return z.reshape(B, 8, 8, 9), r.reshape(B, 8, 8, 3, 8, 8).permute(0, 3, 1, 4, 2, 5).reshape(B, 3, 64, 64)


def test_network_equals_pytorch_layers():
    X = torch.randint(0, 256, (5, 64, 64, 3), dtype=torch.uint8)
    X[0, :32] = 7                                                     # a flat area, so there are ties in the pooling
    y, images = torch.tensor([0, 1, 2, 3, 4]), data.Images(X)
    x = X.float().permute(0, 3, 1, 2)
    lo, hi = x.amin((1, 2, 3), True), x.amax((1, 2, 3), True)
    x = (x - lo) / (hi - lo)
    for block in ('quantum', 'separable'):
        net, grads = Net(block), []
        ours = losses(net, images[:], y, 5.)[0]
        z, r = reference(net, x)
        theirs = F.cross_entropy(net.out(net.block(z)), y) + 5 * F.mse_loss(r, x)
        assert abs(ours - theirs) < 1e-6
        for l in (ours, theirs):
            net.zero_grad(); l.backward()
            grads.append([q.grad.clone() for q in net.parameters()])
        assert max((a - b).abs().max() for a, b in zip(*grads)) < 1e-5


def test_split():
    X, y, part = data.load()
    assert len(X) == 14000 and [(part[y == k] == 2).sum().item() for k in range(5)] == [700] * 5
    for seed in (0, 900):
        (tr, va), (small, va2) = data.draw(y, part, seed, 1.), data.draw(y, part, seed, .1)
        assert (len(tr), len(va), len(small)) == (3000, 1000, 300) and torch.equal(va, va2)
        assert not set(tr.tolist()) & set(va.tolist()) and set(small.tolist()) <= set(tr.tolist())
        assert not (part[torch.cat([tr, va])] == 2).any() and (torch.bincount(y[small]) == 60).all()


def test_same_start():
    nets = []
    for b in ('quantum', 'separable', 'nothing'):
        torch.manual_seed(3); nets.append(Net(b))
    for name in ('e1', 'e2', 'code', 'd0', 'd1', 'd2'):
        a = [torch.cat([p.flatten() for p in getattr(n, name).parameters()]) for n in nets]
        assert torch.equal(a[0], a[1]) and torch.equal(a[0], a[2])
