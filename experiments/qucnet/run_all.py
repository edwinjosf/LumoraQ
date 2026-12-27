"""Run every model of the study, four at a time on one thread each. Finished runs are skipped, interrupted ones resume.

usage: python run_all.py [final|long]
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = [[h, str(s), '--no-augment'] for s in range(10) for h in ('qucnet', 'trig', 'tile', 'noent', 'linear')]
LONG = [[h, str(s), '--epochs', '200', '--no-augment', '--out', os.path.join(HERE, 'results', 'long')] for s in range(10) for h in ('qucnet', 'tile')]


def one(args):
    subprocess.run([sys.executable, os.path.join(HERE, 'train.py'), *args], check=True)


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'final'
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, {'final': FINAL, 'long': LONG}[what]))
