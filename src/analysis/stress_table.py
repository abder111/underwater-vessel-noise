"""Scores on the fixed stress sets; caches predictions in analysis/stress_preds.npz. Usage: python3 analysis/stress_table.py [extra tags]"""
import numpy as np, glob, os, sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '.')
from local_score import load_model, predict
SETS = ['r4_main', 'r2_main'] + [os.path.basename(f)[:-4] for f in sorted(glob.glob('localval_x/*.npz'))]
path = lambda k: f'localval/{k}.npz' if k.startswith('r') else f'localval_x/{k}.npz'
TAGS = ['v7b_val', 'v7n_val', 'v10_val', 'v12_val', 'v14', 'v15'] + sys.argv[1:]
cf = 'analysis/stress_preds.npz'; C = dict(np.load(cf)) if os.path.exists(cf) else {}
for t in TAGS:
    need = [k for k in SETS if f'{t}|{k}' not in C]
    if not need: continue
    m = load_model(t)
    for k in need: C[f'{t}|{k}'] = predict(m, np.load(path(k))['X'])['s'].astype(np.float32)
    np.savez(cf, **C)
G = {'v7': ['v7b_val', 'v7n_val'], 'v10': ['v10_val'], 'v12': ['v12_val'], 'v14': ['v14'], 'v15': ['v15'], 'v15+v14': ['v15', 'v14'], 'sub26': ['v15'] * 3 + ['v14'] * 3 + ['v10_val', 'v12_val']}
for t in sys.argv[1:]: G[t] = [t]
print(f"{'set':10s} " + ' '.join(f'{g:>8s}' for g in G))
for k in SETS:
    y = np.load(path(k))['y']
    print(f'{k:10s} ' + ' '.join(f"{1 - np.sqrt(((np.clip(np.mean([C[f'{t}|{k}'] for t in ts], 0), 0, 1) - y) ** 2).mean()):8.4f}" for g, ts in G.items()))
print('REAL       ' + ' '.join(f'{x:8s}' for x in ['.9062', '.9381', '.9354', '  -', '.9391', '.9446', '.9466']))
