"""Compare our `perimage` channels with the paper's Table 2 (mean over every 27th image)."""
import os

import numpy as np
from skimage.filters import sobel

from data import CACHE

PAPER = {'Red': (6.4017, 4015.0, .2109, .5775), 'Green': (6.6672, 4022.6, .2332, .5898), 'Blue': (6.7971, 4019.2, .2401, .5598),
         'NDVI': (7.0133, 2912.0, .8526, .3098), 'EVI': (2.9599, 6512.0, .2438, .3368), 'Entropy': (7.1627, 1888.4, .9420, .1369)}


def metrics(a):
    """Shannon entropy, variance, spectral flatness (all on a 0-255 scale) and edge density of an image in [0, 1]."""
    q = a.astype(np.float64) * 255
    p = np.bincount(q.astype(np.uint8).ravel(), minlength=256) / q.size
    return (-(p * np.log2(p + 1e-10)).sum(), q.var(), np.exp(np.log(q + 1e-6).mean()) / (q.mean() + 1e-6),
            (sobel(a) > .1).mean())


if __name__ == '__main__':
    X = np.load(os.path.join(CACHE, 'perimage', 'X.npy'), mmap_mode='r')[::27]
    N = len(X)
    X = X.reshape(N, 6, 8, 8, 8, 8).swapaxes(3, 4).reshape(N, 6, 64, 64)
    print('| Channel | Entropy, paper / ours | Variance | Flatness | Edge density |\n|---|---|---|---|---|')
    for c, (name, ref) in enumerate(PAPER.items()):
        m = np.mean([metrics(x) for x in X[:, c]], 0)
        print(f'| {name} | {ref[0]:.2f} / {m[0]:.2f} | {ref[1]:.0f} / {m[1]:.0f} | {ref[2]:.2f} / {m[2]:.2f} | {ref[3]:.2f} / {m[3]:.2f} |')
