"""13-band EuroSAT cache and geometric augmentation for the multispectral runs.

Source: EuroSATallBands.zip from huggingface.co/datasets/torchgeo/eurosat.
Band order in the files: B01 B02 B03 B04 B05 B06 B07 B08 B09 B10 B11 B12 B8A.
Files are sorted by name within each class, so image k here is image k of the RGB cache.
"""
import os

import numpy as np
import tifffile
import torch

from data import CACHE_DIR, CLASSES, split_indices

MS_DIR = os.environ.get('EUROSAT_MS_DIR', os.path.join(CACHE_DIR, 'EuroSATallBands'))
RGB = [3, 2, 1]                                  # B04, B03, B02


def load_ms():
    """(X uint16 (27000, 13, 64, 64) memory-mapped, y)."""
    px, py = os.path.join(CACHE_DIR, 'ms.npy'), os.path.join(CACHE_DIR, 'ms_y.npy')
    if not os.path.exists(py):
        files = [(os.path.join(MS_DIR, c, f), i) for i, c in enumerate(CLASSES)
                 for f in sorted(os.listdir(os.path.join(MS_DIR, c))) if f.endswith('.tif')]
        X = np.lib.format.open_memmap(px, 'w+', np.uint16, (len(files), 13, 64, 64))
        for k, (f, _) in enumerate(files):
            X[k] = tifffile.imread(f).transpose(2, 0, 1)
        X.flush()
        np.save(py, np.array([i for _, i in files], dtype=np.int64))
    return np.load(px, mmap_mode='r'), np.load(py)


def band_stats(X, y):
    """Per-band mean and standard deviation over the 70% training split."""
    p = os.path.join(CACHE_DIR, 'ms_stats.npz')
    if not os.path.exists(p):
        tr = np.sort(split_indices(y)[0])
        n, s, s2 = 0, np.zeros(13), np.zeros(13)
        for i in range(0, len(tr), 1000):
            b = X[tr[i:i + 1000]].astype(np.float64)
            n += b.shape[0] * 64 * 64
            s += b.sum((0, 2, 3))
            s2 += (b ** 2).sum((0, 2, 3))
        np.savez(p, mean=s / n, std=np.sqrt(s2 / n - (s / n) ** 2))
    d = np.load(p)
    return torch.tensor(d['mean'], dtype=torch.float32), torch.tensor(d['std'], dtype=torch.float32)


def augment(x, g, degrees=15.0):
    """Random horizontal and vertical flips and a rotation of up to `degrees`, per image."""
    n = len(x)
    a = (torch.rand(n, generator=g) * 2 - 1) * degrees * np.pi / 180
    fx, fy = (torch.randint(0, 2, (n,), generator=g) * 2.0 - 1 for _ in range(2))
    c, s, z = torch.cos(a), torch.sin(a), torch.zeros(n)
    theta = torch.stack([torch.stack([c * fx, -s * fy, z], 1), torch.stack([s * fx, c * fy, z], 1)], 1)
    grid = torch.nn.functional.affine_grid(theta, x.shape, align_corners=False)
    return torch.nn.functional.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)
