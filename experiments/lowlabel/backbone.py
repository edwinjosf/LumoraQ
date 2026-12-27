"""ImageNet-pretrained ResNet50 backbones for the low-label EuroSAT study.

Two public checkpoints are supported:
  he   the original 2015 weights (He et al.), as distributed with Keras (no top layer)
  rsb  timm 'resnet50_a1_0' (ResNet strikes back), a modern training recipe
Both are loaded into torchvision's ResNet50 with the classification layer removed (2048-d output).
"""
import hashlib
import os

import h5py
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet50

WEIGHTS_DIR = os.environ.get('RESNET_DIR', os.path.expanduser('~/.cache/lowlabel'))
URLS = {
    'he': 'https://storage.googleapis.com/tensorflow/keras-applications/resnet/'
          'resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5',
    'rsb': 'https://github.com/huggingface/pytorch-image-models/releases/download/'
           'v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth',
}


def _path(name):
    p = os.path.join(WEIGHTS_DIR, os.path.basename(URLS[name]))
    if not os.path.exists(p):
        os.makedirs(WEIGHTS_DIR, exist_ok=True)
        torch.hub.download_url_to_file(URLS[name], p)
    return p


def _load_rsb(path):
    """The file predates torch's zip format, so weights_only cannot read it; check its hash first."""
    with open(path, 'rb') as f:
        if not hashlib.sha256(f.read()).hexdigest().startswith('14fe96d1'):
            raise RuntimeError('unexpected checksum for ' + path)
    return torch.load(path, weights_only=False)


def _load_keras(net, path):
    """Copy Keras arrays (HWIO kernels) into torchvision modules."""
    f = h5py.File(path, 'r')

    def get(layer, what):
        return torch.from_numpy(np.array(f[layer][layer][what + ':0']))

    def conv(m, layer):
        m.weight.data.copy_(get(layer, 'kernel').permute(3, 2, 0, 1))
        m.bias = nn.Parameter(get(layer, 'bias').clone())

    def bn(m, layer):
        m.weight.data.copy_(get(layer, 'gamma'))
        m.bias.data.copy_(get(layer, 'beta'))
        m.running_mean.copy_(get(layer, 'moving_mean'))
        m.running_var.copy_(get(layer, 'moving_variance'))
        m.eps = 1.001e-5

    conv(net.conv1, 'conv1_conv')
    bn(net.bn1, 'conv1_bn')
    for s, layer in enumerate([net.layer1, net.layer2, net.layer3, net.layer4], start=2):
        for b, blk in enumerate(layer, start=1):
            pre = f'conv{s}_block{b}_'
            for k in (1, 2, 3):
                conv(getattr(blk, f'conv{k}'), f'{pre}{k}_conv')
                bn(getattr(blk, f'bn{k}'), f'{pre}{k}_bn')
            if blk.downsample is not None:
                conv(blk.downsample[0], pre + '0_conv')
                bn(blk.downsample[1], pre + '0_bn')
                # the 2015 network downsamples in the first 1x1 convolution
                blk.conv1.stride, blk.conv2.stride = blk.conv2.stride, blk.conv1.stride


class ResNet50Features(nn.Module):
    """uint8 RGB batch -> 2048-d pooled features, optionally resizing the input first."""

    def __init__(self, weights='he', size=64):
        super().__init__()
        self.weights, self.size = weights, size
        self.net = resnet50(weights=None)
        if weights == 'he':
            _load_keras(self.net, _path('he'))
            mean, std = [123.68, 116.779, 103.939], [1.0, 1.0, 1.0]
        else:
            self.net.load_state_dict(_load_rsb(_path('rsb')))
            mean, std = [123.675, 116.28, 103.53], [58.395, 57.12, 57.375]
        self.net.fc = nn.Identity()
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.float()
        if self.size != x.shape[-1]:
            x = nn.functional.interpolate(x, size=self.size, mode='bilinear', align_corners=False)
        x = (x - self.mean) / self.std
        if self.weights == 'he':
            x = x.flip(1)                     # BGR input
        return self.net(x.to(memory_format=torch.channels_last))
