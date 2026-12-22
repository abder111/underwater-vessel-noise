"""Compliance check: predictions are per-window. Compare predictions for windows run in a large batch vs one at a time / in a shuffled batch.
Local simulated windows only (no Test.csv)."""
import numpy as np, sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '.')
from local_score import load_model, predict
z = np.load('localval/r5_clock.npz'); X = z['X'][:400]
for tag in ['v17', 't2']:
    m = load_model(tag)
    a = predict(m, X)['s']
    perm = np.random.default_rng(0).permutation(len(X)); b = predict(m, X[perm])['s'][np.argsort(perm)]
    c = np.concatenate([predict(m, X[i:i + 1])['s'] for i in range(40)])
    print(f'{tag}: shuffled batch max diff {np.abs(a - b).max():.2e}; one-by-one (40 windows) max diff {np.abs(a[:40] - c).max():.2e}')
