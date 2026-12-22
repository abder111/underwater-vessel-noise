"""Local sets with the two-group energy law. r4_whole also uses whole recordings for the wrap clips. Atomic writes: running trainers read these lazily."""
import os
from simulate3 import *
bg = backgrounds(select=lambda m: week_holdout(m))
vessel, ctrl = clip_banks('all'); whole, ctrl2 = clip_banks('all', cont=True)
for i, (name, ve, cb, kw) in enumerate([*[(k, vessel, ctrl, v) for k, v in R4SETS.items()], ('r4_whole', whole, ctrl2, dict(rough=.3))]):
    X, y, _, pres = simulate3(np.random.default_rng(4000 + i), bg, ve, cb, 8000, **{**R4, **kw})
    tmp = ROOT / 'localval' / f'.{name}.tmp.npz'; np.savez_compressed(tmp, X=X, y=y, pres=pres); os.replace(tmp, ROOT / 'localval' / f'{name}.npz')
    pos = pres.astype(bool)
    print(name, len(y), 'E[y] %.3f rms %.3f | zero %.3f | y<.01 among passage %.3f | y>.7 %.3f' % (y.mean(), np.sqrt((y ** 2).mean()), (~pos).mean(), (y[pos] < .01).mean(), (y > .7).mean()), flush=True)
