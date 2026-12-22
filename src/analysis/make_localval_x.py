"""Fixed stress sets (r4 mix, held-out background weeks), kept outside localval/ so trainers do not read them."""
import numpy as np, sys, os, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '.')
from simulate5 import simulate5, clip_banks, backgrounds, week_holdout, R4
bg = backgrounds(select=lambda m: week_holdout(m)); vessel, ctrl = clip_banks('all', phases=(0, 5, 10, 15, 20, 25))
SETS = {'x_base': {}, 'x_cell05': dict(cell_jit=.5), 'x_cell1': dict(cell_jit=1.), 'x_rough05': dict(rough=.5), 'x_rough1': dict(rough=1.), 'x_seg': dict(p_seg=1.),
        'x_shift25': dict(p_shift=1., shift_max=.25), 'x_xjit05': dict(), 'x_xjit1': dict()}
for i, (nm, kw) in enumerate(SETS.items()):
    rng = np.random.default_rng(12000 + i)
    X, y, _, pres = simulate5(rng, bg, vessel, ctrl, 6000, **{**R4, **kw})
    if nm.startswith('x_xjit'):
        X = (X + rng.normal(0, {'x_xjit05': .5, 'x_xjit1': 1.}[nm], X.shape)).astype(np.float32)
    np.savez(f'localval_x/{nm}.npz', X=X, y=y, pres=pres); print(nm, len(y), flush=True)
