"""Write paper/numbers.tex from the single-backbone result files (experiments/4class/results/*_rebuilt.json)."""
import json, os
import numpy as np
from scipy.stats import wilcoxon
R = os.path.join(os.path.dirname(__file__), '..', 'experiments', '4class', 'results')
bb = json.load(open(os.path.join(R, 'step4_backbone_rebuild.json')))
out = [r'\newcommand{\BBtest}{%.2f}' % (100 * bb['test_acc_10class'])]
for s, k in [('easy', 'e'), ('median', 'm'), ('hard', 'h')]:
    q = json.load(open(os.path.join(R, f'final_{s}_frozen_quantum_linear_rebuilt.json')))
    c = json.load(open(os.path.join(R, f'final_{s}_frozen_classical8_rebuilt.json')))
    qa = np.array([r['test_acc'] for r in q['runs']]) * 100
    ca = np.array([r['test_acc'] for r in c['runs']]) * 100
    p = wilcoxon(qa, ca).pvalue if np.any(qa != ca) else 1.0
    out += [r'\newcommand{\VQC%s}{%.2f $\pm$ %.2f}' % (k, qa.mean(), qa.std()),
            r'\newcommand{\CL%s}{%.2f $\pm$ %.2f}' % (k, ca.mean(), ca.std()),
            r'\newcommand{\P%s}{%.2f}' % (k, p),
            r'\newcommand{\VQC%sM}{%.2f}' % (k, qa.mean()), r'\newcommand{\CL%sM}{%.2f}' % (k, ca.mean())]
    print(s, qa.round(2), ca.round(2), 'p', round(p, 3))
open(os.path.join(os.path.dirname(__file__), 'numbers.tex'), 'w').write('\n'.join(out) + '\n')
