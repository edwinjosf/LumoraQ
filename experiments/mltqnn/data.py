"""Five-class EuroSAT as in Fan et al. (arXiv 2601.22195): Forest, Industrial, Residential, River and SeaLake, RGB, 64 x 64.

700 images per class are set aside for testing. Every seed draws its own 3,000 training and 1,000 validation images from the rest.
"""
import os

import numpy as np
import torch

from model import places

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..')
CACHE = os.path.join(ROOT, 'checkpoints', 'mltqnn', 'eurosat5.pt')
CLASSES = (1, 4, 7, 8, 9)
TRAIN, VAL, TEST = 600, 200, 700              # per class


def clip(im):
    """Clip each band to its 2nd and 98th percentile. Rounds down to whole numbers, as storing into a uint8 image does."""
    lo, hi = np.percentile(im, [2, 98], axis=(0, 1))
    return np.clip(im, lo, hi).astype(np.uint8)


def build():
    z = np.load(os.path.join(ROOT, 'data', 'eurosat_uint8.npz'))
    X, y = z['X'], z['y']
    first, second = np.random.default_rng(20261230), np.random.default_rng(20261231)
    checked = {c: first.choice(np.flatnonzero(y == c), 800, False) for c in CLASSES}       # images used by check_weights.py
    images, labels, part = [], [], []
    for k, c in enumerate(CLASSES):
        idx = np.flatnonzero(y == c)
        test = second.choice(np.setdiff1d(idx, checked[c]), TEST, False)
        images += [clip(X[i].transpose(1, 2, 0)) for i in idx]
        labels += [k] * len(idx)
        part += list(np.where(np.isin(idx, test), 2, np.where(np.isin(idx, checked[c]), 1, 0)))
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    torch.save({'X': torch.from_numpy(np.stack(images)), 'y': torch.tensor(labels), 'part': torch.tensor(part)}, CACHE)     # part: 2 test, 1 checked, 0 other


def load():
    if not os.path.exists(CACHE):
        build()
    d = torch.load(CACHE, mmap=True, weights_only=True)
    return d['X'], d['y'], d['part']


class Images:
    """Scaled images, 0 to 1 over all bands of an image. images[i] gives the 64 picture parts of each, [n * 64, 192], in the order model.py uses."""
    def __init__(self, X):
        r, c = places(3)
        part = torch.arange(8)
        idx = ((8 * part[:, None, None] + r) * 64 + 8 * part[None, :, None] + c).flatten()
        self.x = X.reshape(len(X), 4096, 3)[:, idx].reshape(len(X), -1)
        self.lo, self.hi = self.x.amin(1, True).float(), self.x.amax(1, True).float()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return ((self.x[i].float() - self.lo[i]) / (self.hi[i] - self.lo[i])).reshape(-1, 192)


def draw(y, part, seed, share):
    """Training and validation indices of one seed. With share 0.1, a tenth of the same training images is used."""
    rng, tr, va = np.random.default_rng(seed), [], []
    y, part = y.numpy(), part.numpy()
    for k in range(5):
        i = rng.permutation(np.flatnonzero((y == k) & (part != 2)))
        tr.append(i[:round(TRAIN * share)]); va.append(i[TRAIN:TRAIN + VAL])
    return torch.from_numpy(np.concatenate(tr)), torch.from_numpy(np.concatenate(va))
