"""The MLTQNN network of Fan et al. with a choice of blocks in the circuit's place.

64 picture parts of 8 x 8 pixels -> shared encoder, nine numbers each -> block -> linear classifier. A decoder rebuilds the picture from the nine numbers (second task).
Everything is channels-last, and starting weights follow Keras, as in the paper's code.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import circuit

PI2 = 2 * math.pi


def glorot(layer, fans):
    nn.init.uniform_(layer.weight, -(6 / fans) ** .5, (6 / fans) ** .5)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def dense(i, o):
    return glorot(nn.Linear(i, o), i + o)


class Pool(torch.autograd.Function):
    """2 x 2 max pooling, channels last. Equal pixels share the gradient. Much less copying than PyTorch's own version in this layout."""
    @staticmethod
    def forward(ctx, x):
        n, h, w, c = x.shape
        x = x.reshape(n, h // 2, 2, w // 2, 2, c)
        m = torch.maximum(x[:, :, 0], x[:, :, 1])
        m = torch.maximum(m[:, :, :, 0], m[:, :, :, 1])
        top = x == m[:, :, None, :, None]
        ctx.save_for_backward(top)
        return m

    @staticmethod
    def backward(ctx, g):
        top = ctx.saved_tensors[0]
        n, h, _, w, _, c = top.shape
        share = g / top.sum((2, 4))
        return (top * share[:, :, None, :, None]).reshape(n, 2 * h, 2 * w, c)


pool = Pool.apply


def corners(x):
    """The four pixels under a 2 x 2 kernel, with a zero row below and a zero column on the right (Keras 'same')."""
    p = F.pad(x, (0, 0, 0, 1, 0, 1))
    return p[:, :-1, :-1], p[:, :-1, 1:], p[:, 1:, :-1], p[:, 1:, 1:]


class Conv(nn.Module):
    """2 x 2 convolution, 2 x 2 max pooling, ReLU"""
    def __init__(self, i, o):
        super().__init__()
        self.l = glorot(nn.Linear(4 * i, o), 4 * i + 4 * o)

    def forward(self, x):
        return pool(self.l(torch.cat(corners(x), -1))).relu()


class Depthwise(nn.Module):
    """The same, with one 2 x 2 kernel per channel"""
    def __init__(self, c):
        super().__init__()
        self.w = nn.Parameter(torch.empty(4, c).uniform_(-(6 / 8) ** .5, (6 / 8) ** .5))
        self.b = nn.Parameter(torch.zeros(c))

    def forward(self, x):
        return pool(sum(w * p for w, p in zip(self.w, corners(x))) + self.b).relu()


class Up(nn.Module):
    """2 x 2 transposed convolution with stride 2"""
    def __init__(self, i, o):
        super().__init__()
        self.o, self.l, self.b = o, glorot(nn.Linear(i, 4 * o, bias=False), 4 * i + 4 * o), nn.Parameter(torch.zeros(o))

    def forward(self, x):
        n, h, w, _ = x.shape
        return self.l(x).reshape(n, h, w, 2, 2, self.o).permute(0, 1, 3, 2, 4, 5).reshape(n, 2 * h, 2 * w, self.o) + self.b


# ---- blocks: [B, 8, 8, 9] -> [B, outputs]

class Quantum(nn.Module):
    outputs = 64

    def __init__(self, entangling=True, train=True):
        super().__init__()
        self.entangling = entangling
        self.conv = nn.Parameter(torch.rand(144) * PI2, requires_grad=train and entangling)
        self.loc = nn.Parameter(torch.rand(54) * PI2, requires_grad=train)

    def forward(self, z):
        return circuit.features(z, self.conv, self.loc, self.entangling)


class TwoConv(nn.Module):
    """The paper's classical counterpart: two 2 x 2 convolutions with `width` and 16 kernels"""
    outputs = 64

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(Conv(9, width), Conv(width, 16))

    def forward(self, z):
        return self.net(z).flatten(1)


class Separable(nn.Module):
    """The same two steps without the narrow layer: one 2 x 2 kernel per channel, then 16 mixtures of the nine channels"""
    outputs = 64

    def __init__(self):
        super().__init__()
        self.first, self.mix = Depthwise(9), dense(9, 16)

    def forward(self, z):
        return pool(self.mix(self.first(z))).relu().flatten(1)


class Factorised(nn.Module):
    """Like the circuit, weights for whole rows, whole columns and the nine channels: 8 -> 2, 8 -> 2 and 9 -> 16, then ReLU"""
    outputs = 64

    def __init__(self):
        super().__init__()
        self.rows, self.cols, self.mix = (glorot(nn.Linear(8, 2, bias=False), 10), glorot(nn.Linear(8, 2, bias=False), 10), dense(9, 16))

    def forward(self, z):
        z = self.rows(z.permute(0, 2, 3, 1))              # [B, col, 9, 2]
        z = self.cols(z.permute(0, 2, 3, 1))              # [B, 9, 2, 2]
        return self.mix(z.permute(0, 2, 3, 1)).relu().flatten(1)


def quarters(z):
    return z.reshape(-1, 2, 4, 2, 4, z.shape[-1]).mean((2, 4)).flatten(1)


class Nothing(nn.Module):
    """The nine numbers averaged over each quarter of the picture"""
    outputs = 36

    def forward(self, z):
        return quarters(z)


class Cosine(nn.Module):
    """The same after a fixed cosine and sine, so a nonlinearity without weights"""
    outputs = 72

    def forward(self, z):
        return quarters(torch.cat([z.cos(), z.sin()], -1))


BLOCKS = {
    'quantum': Quantum,
    'narrow': lambda: TwoConv(2),
    'separable': Separable,
    'factorised': Factorised,
    'wide': lambda: TwoConv(9),
    'nothing': Nothing,
    'cosine': Cosine,
    'no_entangling': lambda: Quantum(entangling=False),
    'untrained': lambda: Quantum(train=False),
}


class Net(nn.Module):
    def __init__(self, block, classes=5):
        super().__init__()
        self.e1, self.e2, self.code = Conv(3, 12), Conv(12, 16), dense(64, 9)
        self.d0, self.d1, self.d2 = dense(9, 64), Up(16, 12), Up(12, 3)
        self.block = BLOCKS[block]()
        self.out = dense(self.block.outputs, classes)

    def forward(self, x):
        """x: [B, 64, 64, 3] -> class scores and the rebuilt picture parts, in the order of parts(x)"""
        B, p = x.shape[0], parts(x)
        z = self.code(self.e2(self.e1(p)).flatten(1))
        r = self.d2(self.d1(self.d0(z).relu().reshape(-1, 2, 2, 16)).relu()).sigmoid()
        return self.out(self.block(z.reshape(B, 8, 8, 9))), r

    def count(self):
        """Trained weights of the block and of the whole network"""
        n = lambda m: sum(q.numel() for q in m.parameters() if q.requires_grad)
        return n(self.block), n(self)


def parts(x):
    B = x.shape[0]
    return x.reshape(B, 8, 8, 8, 8, 3).permute(0, 1, 3, 2, 4, 5).reshape(B * 64, 8, 8, 3)
