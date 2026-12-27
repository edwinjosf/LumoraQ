"""QuCNet rebuilt from the paper's supplement and poster, with the blocks that can stand in for its circuits.

The convolutional encoder is the same in every model. Only what sits between its 64 features and the last linear
layer changes. Weight counts for ten classes match the poster: 78,106 with circuits and 78,042 without.
"""
import ctypes
import math
import os
import subprocess

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
SLOPE = 0.01
_lib = None


def lib():
    global _lib
    if _lib is None:
        so, src = os.path.join(HERE, 'bn_fast.so'), os.path.join(HERE, 'bn_fast.cpp')
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            tmp = f'{so}.{os.getpid()}'
            subprocess.check_call(['g++', '-O3', '-march=native', '-shared', '-fPIC', src, '-o', tmp])
            os.replace(tmp, so)
        _lib = ctypes.CDLL(so)
    return _lib


def ptr(t):
    return ctypes.c_void_p(t.data_ptr())


class FastBN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, beta, run_mean, run_var, slope, pool):
        x = x.contiguous(memory_format=torch.channels_last)
        n, c, h, w = x.shape
        size = [ctypes.c_long(v) for v in (n, h, w, c)]
        mean, var = torch.empty(c), torch.empty(c)
        lib().bn_stats(ptr(x), *size, ptr(mean), ptr(var))
        std = (var + 1e-5).sqrt()
        k = gamma / std
        d = beta - mean * k
        y = torch.empty((n, c, h // pool, w // pool), memory_format=torch.channels_last)
        lib().bn_forward(ptr(x), *size, ptr(k), ptr(d), ctypes.c_float(slope), ctypes.c_long(pool), ptr(y))
        m = n * h * w
        run_mean.lerp_(mean, .1); run_var.lerp_(var * m / (m - 1), .1)
        ctx.save_for_backward(x, mean, std, k, d)
        ctx.rest = size, slope, pool
        return y

    @staticmethod
    def backward(ctx, g):
        x, mean, std, k, d = ctx.saved_tensors
        size, slope, pool = ctx.rest
        g = g.contiguous(memory_format=torch.channels_last)
        gx, dg, db = torch.empty_like(x), torch.empty_like(mean), torch.empty_like(mean)
        lib().bn_backward(ptr(x), ptr(g), *size, ptr(mean), ptr(std), ptr(k), ptr(d), ctypes.c_float(slope),
                          ctypes.c_long(pool), ptr(gx), ptr(dg), ptr(db))
        return gx, dg, db, None, None, None, None


class ConvBN(nn.Module):
    """Convolution, batch norm, then an optional leaky ReLU and 2 x 2 average pool."""

    def __init__(self, a, b, size, slope=1., pool=1, fast=True):
        super().__init__()
        self.conv = nn.Conv2d(a, b, size, padding=size // 2)
        self.bn = nn.BatchNorm2d(b)
        self.slope, self.pool, self.fast = slope, pool, fast

    def forward(self, x):
        with torch.autocast('cpu', torch.bfloat16, enabled=self.fast):
            x = self.conv(x)
        if self.training and self.fast:
            b = self.bn
            return FastBN.apply(x, b.weight, b.bias, b.running_mean, b.running_var, self.slope, self.pool)
        x = self.bn(x.float())
        if self.slope != 1:
            x = F.leaky_relu(x, self.slope)
        return F.avg_pool2d(x, 2) if self.pool == 2 else x


class Block(nn.Module):
    def __init__(self, a, b, fast=True):
        super().__init__()
        self.c1 = ConvBN(a, b, 3, SLOPE, 2, fast)
        self.c2 = ConvBN(b, b, 3, fast=fast)
        self.skip = ConvBN(a, b, 1, pool=2, fast=fast)

    def forward(self, x):
        return F.leaky_relu(self.c2(self.c1(x)) + self.skip(x), SLOPE)


def rx(t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return torch.stack([torch.complex(c, 0 * c), torch.complex(0 * s, -s), torch.complex(0 * s, -s), torch.complex(c, 0 * c)], -1).view(*t.shape, 2, 2)


def ry(t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return torch.stack([c, -s, s, c], -1).view(*t.shape, 2, 2).to(torch.complex64)


def kron(g):
    """[k, 4, 2, 2] one-qubit gates to [k, 16, 16]; wire 0 is the most significant bit."""
    m = g[:, 0]
    for q in range(1, 4):
        m = torch.einsum('kab,kcd->kacbd', m, g[:, q]).reshape(len(g), 2 * m.shape[1], -1)
    return m


def cnot_chain():
    """CNOT(0,1), then CNOT(1,2), then CNOT(2,3)."""
    m = torch.zeros(16, 16)
    for i in range(16):
        b = [(i >> (3 - q)) & 1 for q in range(4)]
        for q in range(3):
            b[q + 1] ^= b[q]
        m[sum(v << (3 - q) for q, v in enumerate(b)), i] = 1
    return m


BITS = torch.tensor([[(i >> (3 - q)) & 1 for q in range(4)] for i in range(16)]).float()


class Circuits(nn.Module):
    """Sixteen 4-qubit circuits that share four sets of 16 angles in turn; each returns its 16 outcome probabilities.

    H, RZ(feature), RX, CNOTs, RX, CNOTs, RX, RY. Simulated exactly.
    """

    def __init__(self, entangle=True):
        super().__init__()
        self.theta = nn.Parameter(2 * math.pi * torch.rand(4, 16))
        self.register_buffer('cx', (cnot_chain() if entangle else torch.eye(16)).to(torch.complex64))

    def unitary(self):
        t = self.theta
        last = torch.matmul(ry(t[:, 9::2]), rx(t[:, 8::2]))         # RX is applied first, then RY, on each wire
        return kron(last) @ self.cx @ kron(rx(t[:, 4:8])) @ self.cx @ kron(rx(t[:, :4]))

    def forward(self, f):
        x = f.view(-1, 16, 4)
        phase = x @ (BITS.T - .5)                                    # RZ phases of the product state, [n, 16, 16]
        psi = torch.complex(torch.cos(phase), torch.sin(phase)) / 4
        out = torch.einsum('kab,nrkb->nrka', self.unitary(), psi.view(-1, 4, 4, 16))
        return (out.real ** 2 + out.imag ** 2).reshape(-1, 256)


class Coins(nn.Module):
    """Same inputs, outputs, sharing pattern and number of weights as Circuits, without a circuit.

    Each group of four features goes through a 4 x 4 matrix. The four results are read as the log-odds of four
    independent coins, and the output is the probability of each of the 16 ways they can land.
    """

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(4, 4, 4) - .5)

    def forward(self, f):
        z = torch.einsum('kab,nrkb->nrka', self.weight, f.view(-1, 4, 4, 4))
        logp = F.logsigmoid(z) @ BITS.T + F.logsigmoid(-z) @ (1 - BITS.T)
        return logp.exp().reshape(-1, 256)


class Trig(nn.Module):
    """Another classical block with the same size: a 4 x 4 matrix per group, then sine and cosine of the four results and
    of their doubles. This is the kind of function a circuit computes, but without states or entanglement."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(4, 4, 4) - .5)

    def forward(self, f):
        z = torch.einsum('kab,nrkb->nrka', self.weight, f.view(-1, 4, 4, 4))
        return torch.cat([z.cos(), z.sin(), (2 * z).cos(), (2 * z).sin()], -1).reshape(-1, 256) / 16


class Rect(nn.Module):
    """A third classical block with the same size: a 4 x 4 matrix per group, then the positive and negative parts of the
    four results on their own and after subtracting 1."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(4, 4, 4) - .5)

    def forward(self, f):
        z = torch.einsum('kab,nrkb->nrka', self.weight, f.view(-1, 4, 4, 4))
        return torch.cat([F.relu(z), F.relu(-z), F.relu(z - 1), F.relu(-z - 1)], -1).reshape(-1, 256) / 16


class Net(nn.Module):
    def __init__(self, head, classes=10, fast=True):
        super().__init__()
        self.blocks = nn.Sequential(Block(3, 16, fast), Block(16, 32, fast), Block(32, 64, fast))
        self.head = head
        self.mid = {'qucnet': Circuits, 'noent': lambda: Circuits(False), 'coins': Coins, 'trig': Trig, 'rect': Rect}.get(head, nn.Identity)()
        self.fc = nn.Linear(64 if head == 'linear' else 256, classes)

    def forward(self, x):
        x = self.blocks(x).float()
        if self.head == 'grid':                                     # 2 x 2 average pool: 64 x 4 = 256 inputs
            return self.fc(F.adaptive_avg_pool2d(x, 2).flatten(1))
        x = x.mean((2, 3))
        if self.head == 'linear':
            return self.fc(x)
        x = math.pi * torch.tanh(x)
        return self.fc(x.repeat(1, 4) if self.head == 'tile' else self.mid(x))


HEADS = ('qucnet', 'coins', 'trig', 'rect', 'noent', 'tile', 'grid', 'linear')
