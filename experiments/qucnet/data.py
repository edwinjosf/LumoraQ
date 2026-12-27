"""EuroSAT RGB images as one array, and the splits.

usage: python data.py <folder with the ten class folders, or the EuroSAT zip>
"""
import io
import os
import sys
import zipfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
X, Y = os.path.join(HERE, 'images.npy'), os.path.join(HERE, 'labels.npy')


def build(src):
    from PIL import Image
    if src.endswith('.zip'):
        z = zipfile.ZipFile(src)
        files = {n: (lambda n=n: io.BytesIO(z.read(n))) for n in z.namelist() if n.endswith('.jpg')}
    else:
        files = {os.path.join(d, f): (lambda p=os.path.join(d, f): p) for d, _, fs in os.walk(src) for f in fs if f.endswith('.jpg')}
    names = sorted(files, key=lambda n: n.replace(os.sep, '/').split('/')[-2:])
    cls = [n.replace(os.sep, '/').split('/')[-2] for n in names]
    classes = sorted(set(cls))
    assert len(names) == 27000 and len(classes) == 10, (len(names), classes)
    np.save(X, np.stack([np.asarray(Image.open(files[n]()).convert('RGB')) for n in names]).transpose(0, 3, 1, 2))
    np.save(Y, np.array([classes.index(c) for c in cls]))


def load():
    return torch.from_numpy(np.load(X)), torch.from_numpy(np.load(Y))


def split(y, seed):
    """Stratified 80/20 split, the paper's protocol. A different one for every seed."""
    g, tr, te = np.random.RandomState(seed), [], []
    for c in range(10):
        i = g.permutation(np.flatnonzero(y.numpy() == c))
        k = len(i) // 5
        te.append(i[:k]); tr.append(i[k:])
    return torch.from_numpy(np.concatenate(tr)), torch.from_numpy(np.concatenate(te))


if __name__ == '__main__':
    build(sys.argv[1])
