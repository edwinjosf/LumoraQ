"""QMC-Net (arXiv 2604.11817) with interchangeable patch encoders.

Every model has the same 8,853 classical weights: one linear layer per channel from an 8 x 8 patch to
Q = 6, 6, 6, 8, 4, 7 numbers, a 1 x 1 convolution with spatial softmax, and a 37-128-10 classifier. Only the block
between the linear layers and the attention head changes:

qmc      the paper's band-specific circuits (543 angles)
noent    the same circuits without any multi-qubit gate (414 angles)
realamp  one generic Real Amplitudes ansatz for all bands, three layers (148 angles)
dense    a two-layer classical network per band, never larger than that band's circuit (530 weights)
cos      cos(x), no weights: what the angle embedding alone gives when Z is measured directly
none     nothing, the paper's "No Quantum Circuits" ablation. The patch encoder is then purely linear.

`cnn` is a separate small convolutional network with no more weights than QMC-Net in total.
"""
import torch
import torch.nn as nn

from circuits import EntropyCircuit, EVICircuit, NDVICircuit, RealAmplitudes, RGBCircuit

QUBITS = (6, 6, 6, 8, 4, 7)             # R, G, B, NDVI, EVI, entropy
HIDDEN = (6, 6, 6, 7, 8, 7)
DROPOUT = 0.3


class Dense(nn.Sequential):
    def __init__(self, q, h):
        super().__init__(nn.Linear(q, h), nn.ReLU(), nn.Linear(h, q, bias=False), nn.Tanh())


class Cos(nn.Module):
    def forward(self, x):
        return torch.cos(x)


def blocks(kind):
    if kind in ('qmc', 'noent'):
        e = kind == 'qmc'
        return [RGBCircuit(e), RGBCircuit(e), RGBCircuit(e), NDVICircuit(e), EVICircuit(e), EntropyCircuit(e)]
    if kind == 'realamp':
        return [RealAmplitudes(q) for q in QUBITS]
    if kind == 'dense':
        return [Dense(q, h) for q, h in zip(QUBITS, HIDDEN)]
    return [{'cos': Cos, 'none': nn.Identity}[kind]() for _ in QUBITS]


class QMCNet(nn.Module):
    def __init__(self, kind, residual=False):
        super().__init__()
        self.proj = nn.ModuleList(nn.Linear(64, q) for q in QUBITS)
        self.att = nn.Conv2d(37, 1, 1)
        self.res = nn.Sequential(nn.Conv2d(37, 37, 3, padding=1), nn.BatchNorm2d(37)) if residual else None
        self.mlp = nn.Sequential(nn.Linear(37, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(DROPOUT),
                                 nn.Linear(128, 10))
        self.mid = nn.ModuleList(blocks(kind))      # last, so the shared layers start identical for a seed

    def forward(self, x):
        B = len(x)
        f = [m(p(x[:, i].reshape(-1, 64))) for i, (p, m) in enumerate(zip(self.proj, self.mid))]
        f = torch.cat(f, 1).reshape(B, 64, 37).transpose(1, 2).reshape(B, 37, 8, 8)
        if self.res is not None:
            f = torch.relu(f + self.res(f))
        a = torch.softmax(self.att(f).flatten(1), 1).reshape(B, 1, 8, 8)
        return self.mlp((a * f).sum((2, 3)))


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o):
            return [nn.Conv2d(i, o, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
        self.net = nn.Sequential(*block(6, 12), *block(12, 20), *block(20, 28), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Dropout(DROPOUT), nn.Linear(28, 10))

    def forward(self, x):
        B = len(x)
        return self.net(x.reshape(B, 6, 8, 8, 8, 8).transpose(3, 4).reshape(B, 6, 64, 64))


def build(name):
    if name == 'cnn':
        return SmallCNN()
    if name == 'qmc-small':                 # exploratory: circuits start close to the identity
        m = QMCNet('qmc')
        with torch.no_grad():
            for p in m.mid.parameters():
                p.uniform_(-.1, .1)
        return m
    kind, _, res = name.partition('+')
    return QMCNet(kind, res == 'res')


if __name__ == '__main__':
    for name in ('qmc', 'noent', 'realamp', 'dense', 'cos', 'none', 'qmc+res', 'dense+res', 'cnn'):
        m = build(name)
        mid = sum(p.numel() for p in m.mid.parameters()) if name != 'cnn' else 0
        print(name, sum(p.numel() for p in m.parameters()) - mid, '+', mid)
