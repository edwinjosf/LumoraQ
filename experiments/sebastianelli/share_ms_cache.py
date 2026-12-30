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
    np.save(MS_SHARED, X.astype(np.int16))
    print('saved', MS_SHARED, X.shape)
