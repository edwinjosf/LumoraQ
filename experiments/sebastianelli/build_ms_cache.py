"""Build the 13-band EuroSAT cache (uint16, [N,13,64,64]) used by the Sebastianelli re-creation.

usage: python build_ms_cache.py <EuroSAT_MS folder with one sub-folder per class> [out.npz]

Images are read in the same order as the RGB cache (classes in CLASSES order, files sorted by
name), so the fixed 70/15/15 split of experiments/4class/common.py selects the same scenes in both.
"""
import os
import sys

import numpy as np
import tifffile

CLASSES = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
           'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def main(src, out):
    n = sum(len([f for f in os.listdir(os.path.join(src, c)) if f.endswith('.tif')]) for c in CLASSES)
    X = np.zeros((n, 13, 64, 64), dtype=np.uint16)
    y = np.zeros(n, dtype=np.int64)
    names = []
    i = 0
    for ci, c in enumerate(CLASSES):
        for f in sorted(f for f in os.listdir(os.path.join(src, c)) if f.endswith('.tif')):
            a = tifffile.imread(os.path.join(src, c, f))
            assert a.shape == (64, 64, 13), (f, a.shape)
            X[i] = a.transpose(2, 0, 1)
            y[i] = ci
            names.append(f[:-4])
            i += 1
        print(c, i, flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, X=X, y=y, names=np.array(names))
    print('saved', out, X.shape)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'data', 'eurosat_ms_uint16.npz'))
