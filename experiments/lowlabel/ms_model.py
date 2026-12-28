"""The model of Bui and Vo (ECIS 2026): ResNet50, frozen up to the third residual stage, plus a head.

Stated in the paper: 13-band input, layers up to the third residual block frozen, last block and head trained;
heads: two-layer classifier with a hidden layer of moderate width; compact MLP matched in weights to the
quantum head; Linear projection to n values, angle encoding on n = 4 or 8 qubits, single-qubit rotations and
fixed entangling gates, Pauli expectation values, Linear to 10 logits.
Not stated: the 13-band adaptation of the first layer, hidden width, activation, circuit depth and
entangling pattern, scaling of the angles. These are options here.
"""
import copy
import math
import os

import torch
import torch.nn as nn
from safetensors.torch import load_file
from torchvision.models import resnet50

from backbone import WEIGHTS_DIR
from heads import Circuit
from ms_data import RGB

WEIGHTS = 'https://huggingface.co/timm/resnet50.tv_in1k/resolve/main/model.safetensors'   # torchvision V1


def load_resnet():
    """(frozen prefix: conv1 ... layer3, trainable layer4), with a 13-band first layer."""
    path = os.path.join(WEIGHTS_DIR, 'resnet50_tv_in1k.safetensors')
    if not os.path.exists(path):
        os.makedirs(WEIGHTS_DIR, exist_ok=True)
        torch.hub.download_url_to_file(WEIGHTS, path)
    net = resnet50(weights=None)
    net.load_state_dict(load_file(path), strict=False)
    w = net.conv1.weight.data
    conv = nn.Conv2d(13, 64, 7, 2, 3, bias=False)
    # RGB filters for B04, B03, B02; their mean for the other bands; scaled to keep the response size
    conv.weight.data = w.mean(1, keepdim=True).repeat(1, 13, 1, 1)
    conv.weight.data[:, RGB] = w
    conv.weight.data *= 3 / 13
    prefix = nn.Sequential(conv, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)
    for p in prefix.parameters():
        p.requires_grad = False
    return prefix.eval().to(memory_format=torch.channels_last), net.layer4.to(memory_format=torch.channels_last)


class CircuitHead(nn.Module):
    def __init__(self, n=8, layers=2, kind='strong', scale='tanh'):
        super().__init__()
        self.pre, self.post = nn.Linear(2048, n), nn.Linear(n, 10)
        self.circuit, self.scale = Circuit(n, layers, kind), scale
        self.norm = nn.BatchNorm1d(n) if scale == 'bn' else nn.Identity()
        # 'ry' follows the common transfer-learning circuit: Hadamards before the encoding (an offset of pi/2
        # on every RY angle), then RY layers with CNOTs, starting from small weights
        self.offset = math.pi / 2 if kind == 'ry' else 0.0
        self.angles = nn.Parameter(0.01 * torch.randn(self.circuit.shape) if kind == 'ry'
                                   else torch.rand(self.circuit.shape) * 2 * math.pi)

    def forward(self, f):
        a = self.norm(self.pre(f))
        if self.scale in ('tanh', 'bn'):
            a = torch.tanh(a) * math.pi / 2
        elif self.scale == 'tanhpi':
            a = torch.tanh(a) * math.pi
        return self.post(self.circuit(a[None] + self.offset, self.angles[None])[0])


def make_head(name):
    """full256 / full512 / linear / relu8 / tanh8 / relu4 / tanh4 / none8 / q<n>-<kind>-<layers>-<scale>"""
    if name.startswith('full'):
        h = int(name[4:])
        return nn.Sequential(nn.Linear(2048, h), nn.ReLU(), nn.Linear(h, 10))
    if name == 'linear':
        return nn.Linear(2048, 10)
    if name.startswith('q'):
        n, kind, layers, scale = name[1:].split('-')
        return CircuitHead(int(n), int(layers), kind, scale)
    act, n = (nn.ReLU if name[:4] == 'relu' else nn.Tanh), int(name[4:])
    if name.startswith('none'):
        return nn.Sequential(nn.Linear(2048, n), nn.Tanh(), nn.Linear(n, 10))
    return nn.Sequential(nn.Linear(2048, n), act(), nn.Linear(n, n), act(), nn.Linear(n, 10))


class Tail(nn.Module):
    """layer4 + pooling + head: everything that is trained."""

    def __init__(self, layer4, head):
        super().__init__()
        self.layer4, self.head = copy.deepcopy(layer4), head

    def forward(self, z):
        with torch.autocast('cpu', dtype=torch.bfloat16):
            f = self.layer4(z).mean((2, 3))
        return self.head(f.float())
