"""Run every model and seed, one process per core. Finished runs are skipped, interrupted ones resume."""
import os
import queue
import subprocess
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = [(m, s) for s in range(10) for m in ('qmc', 'dense', 'none', 'cos', 'noent')]
JOBS += [('cnn', s) for s in range(10)]
JOBS += [(m, s) for s in range(5) for m in ('dense+res', 'realamp', 'qmc+res')]

# exploratory, added after the main result: python train.py qmc-small <0-4> --out results/exploratory


def worker(core, q):
    while True:
        try:
            m, s = q.get_nowait()
        except queue.Empty:
            return
        cmd = [sys.executable, os.path.join(HERE, 'train.py'), m, str(s)]
        if sys.platform == 'linux':
            cmd = ['taskset', '-c', str(core)] + cmd
        with open(os.path.join(HERE, 'logs', f'{m}_s{s}.log'), 'a') as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, 'OMP_NUM_THREADS': '1'})


if __name__ == '__main__':
    os.makedirs(os.path.join(HERE, 'logs'), exist_ok=True)
    q = queue.Queue()
    for j in JOBS:
        q.put(j)
    ts = [threading.Thread(target=worker, args=(c, q)) for c in range(os.cpu_count())]
    [t.start() for t in ts]
    [t.join() for t in ts]
