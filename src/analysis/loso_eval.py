"""Station-holdout evaluation: in-distribution held-out weeks vs left-out recorders (dense real-clock grid and sparse duty-cycled windows). r4 recipe."""
import numpy as np, pandas as pd, sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '.')
from simulate import BackgroundBank
from simulate3 import simulate3, clip_banks, week_holdout, R4, ROOT
from local_score import load_model, predict
EXC = ['SM2M', 'ST300_201650217', '8210_ST600']
isexc = lambda m: np.any([m['recorder'].str.contains(x, regex=False).to_numpy() for x in EXC], 0)
vessel, ctrl = clip_banks('all', phases=(0, 5, 10, 15, 20, 25))
tags = sys.argv[1:] or ['loA', 'loB']
M = {t: load_model(t) for t in tags}
for nm, grid, sel in [('in-distribution weeks', 'bg2', lambda m: week_holdout(m) & ~isexc(m)), ('left-out recorders', 'bg2', isexc),
                      ('left-out, real clock', 'bg3', isexc)]:
    bg = BackgroundBank(ROOT / f'{grid}_grid.npy', ROOT / f'{grid}_meta.parquet', select=sel, exc_soft=1e9, exc_hard=1e9, site_power=.5)
    for kind, kw in [('mix', dict(rough=.3)), ('zero only', dict(p_zero=1., rough=.3))]:
        X, y, _, pres = simulate3(np.random.default_rng(555), bg, vessel, ctrl, 5000, **{**R4, **kw, **({'p_mask_first': 0., 'p_mask_last': 0., 'p_mask_mid': 0.} if grid == 'bg3' else {})})
        line = f'{nm:22s} {kind:9s}:'
        for t, m in M.items():
            s = np.clip(predict(m, X)['s'], 0, 1); line += f' {t} {1 - np.sqrt(((s - y) ** 2).mean()):.4f}' + (f' (FA {(s > .1).mean():.3f})' if kind != 'mix' else '')
        print(line, flush=True)
