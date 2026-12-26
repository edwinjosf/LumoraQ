"""Six QMC-Net channels (R, G, B, NDVI, EVI, entropy) from the 13-band EuroSAT images.

usage: python data.py <folder with one sub-folder of .tif files per class>

The paper does not say how its model inputs are scaled, so three versions are written, one folder each:

zscore    raw R, G, B and NDVI, EVI from reflectances clipped to [-1, 1]; train.py then standardizes every
          channel with the mean and deviation of the training images
fixed     R, G, B divided by 3000 and clipped to [0, 1]; NDVI as is; EVI from raw 16-bit values, clipped to [-1, 1]
perimage  every channel min-max scaled within each image, EVI from raw values clipped to [-1, 1]. This reproduces
          the paper's Table 2 statistics for NDVI, EVI and entropy, but not for R, G, B (channel_stats.py)

The entropy map is the rank entropy (disk of radius 5) of the grayscale image, min-max scaled per image.
"""
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch

CLASSES = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
           'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']
SCALINGS = ('zscore', 'fixed', 'perimage')
CACHE = os.environ.get('QMCNET_CACHE', os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    '..', '..', 'data', 'qmcnet'))


def minmax(a):
    lo, hi = a.min((-2, -1), keepdims=True), a.max((-2, -1), keepdims=True)
    return (a - lo) / (hi - lo + 1e-8)


def evi(r, b, n):
    with np.errstate(divide='ignore', invalid='ignore'):
        e = 2.5 * (n - r) / (n + 6 * r - 7.5 * b + 1)
    return np.clip(np.nan_to_num(e, nan=0.0), -1, 1)


def channels(path):
    """The six channels under each scaling, (3, 6, 64, 64)."""
    import tifffile
    from skimage.color import rgb2gray
    from skimage.filters import rank
    from skimage.morphology import disk
    a = tifffile.imread(path).astype(np.float64)
    rgb = a[..., [3, 2, 1]].transpose(2, 0, 1)                  # B4, B3, B2
    r, b, n = a[..., 3], a[..., 1], a[..., 7]                   # n = B8
    ndvi = (n - r) / (n + r + 1e-8)
    e_raw, e_ref = evi(r, b, n), evi(r / 1e4, b / 1e4, n / 1e4)
    gray = (rgb2gray(minmax(rgb).transpose(1, 2, 0)) * 255).astype(np.uint8)
    ent = minmax(rank.entropy(gray, disk(5)))
    return np.stack([np.stack([*rgb, ndvi, e_ref, ent]),
                     np.stack([*np.clip(rgb / 3000, 0, 1), ndvi, e_raw, ent]),
                     np.stack([*minmax(rgb), minmax(ndvi), minmax(e_raw), ent])]).astype(np.float32)


def build(root):
    files = [(c, f) for c, name in enumerate(CLASSES) for f in sorted(glob.glob(os.path.join(root, name, '*.tif')))]
    N = len(files)
    out = []
    for s in SCALINGS:
        os.makedirs(os.path.join(CACHE, s), exist_ok=True)
        out.append(np.lib.format.open_memmap(os.path.join(CACHE, s, 'X.npy'), 'w+', np.float32, (N, 6, 64, 64)))
    with Pool() as p:
        for i, x in enumerate(p.imap(channels, [f for _, f in files], chunksize=50)):
            # 64 patches of 64 pixels, row by row
            x = x.reshape(3, 6, 8, 8, 8, 8).swapaxes(3, 4).reshape(3, 6, 64, 64)
            for o, xs in zip(out, x):
                o[i] = xs
    np.save(os.path.join(CACHE, 'y.npy'), np.array([c for c, _ in files]))
    print(N, 'images saved to', CACHE)


def load(scaling):
    """Patches (N, 6, 64 patches, 64 pixels) and labels. Memory-mapped, so parallel runs share one copy."""
    X = np.load(os.path.join(CACHE, scaling, 'X.npy'), mmap_mode='c')
    return torch.from_numpy(X), torch.from_numpy(np.load(os.path.join(CACHE, 'y.npy')))


def split(y, seed):
    """Stratified 70/15/15 split, a different one for every seed and the same for all models."""
    g = np.random.RandomState(seed)
    parts = [[], [], []]
    for c in range(len(CLASSES)):
        idx = g.permutation(np.where(y.numpy() == c)[0])
        a, b = round(.7 * len(idx)), round(.85 * len(idx))
        for part, sel in zip(parts, (idx[:a], idx[a:b], idx[b:])):
            part.extend(sel)
    return [torch.tensor(np.array(p)) for p in parts]


if __name__ == '__main__':
    build(sys.argv[1])
