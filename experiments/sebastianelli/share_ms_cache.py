"""Rewrite the 13-band cache of build_ms_cache.py as a plain array file that parallel runs can share.

Each run of recreate.py otherwise loads its own 2.9 GB copy, so six at once do not fit in 16 GB.
The values are unchanged. The .npz can be deleted afterwards.

usage: python share_ms_cache.py
"""
import numpy as np

from recreate import MS_CACHE, MS_SHARED

if __name__ == '__main__':
    d = np.load(MS_CACHE)
    X = d['X']
    assert X.max() < 2 ** 15
    np.save(MS_SHARED[:-4] + '_y.npy', d['y'])
    out = np.lib.format.open_memmap(MS_SHARED, 'w+', np.int16, X.shape)
    for i in range(0, len(X), 1000):            # in parts, to keep the memory use at one copy
        out[i:i + 1000] = X[i:i + 1000]
    out.flush()
    print('saved', MS_SHARED, X.shape)
