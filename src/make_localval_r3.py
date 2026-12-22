"""Local sets with the container audio: r3_main/r3_clean use whole recordings for wrap clips; r3_ext uses only the extensions as passages.
Rebuilt when more containers arrive (then re-score every model)."""
import os
from simulate3 import *
bg = backgrounds(select=lambda m: week_holdout(m))
_, ctrl = clip_banks('all'); whole, ctrl2 = clip_banks('all', cont=True)
ext = ReferenceBank(ROOT / 'vtuad_ext.npz', ROOT / 'vtuad_ext_index.csv', phases=(0, 10, 20))
for i, (name, b, cb, kw) in enumerate([('r3_main', whole, ctrl2, dict(rough=.3)), ('r3_clean', whole, ctrl2, {}), ('r3_ext', ext, ctrl, dict(rough=.3))]):
    X, y, _, pres = simulate3(np.random.default_rng(3000 + i), bg, b, cb, 8000, **{**R2, **kw})
    tmp = ROOT / 'localval' / f'.{name}.tmp.npz'; np.savez_compressed(tmp, X=X, y=y, pres=pres); os.replace(tmp, ROOT / 'localval' / f'{name}.npz')
    print(name, len(y), 'E[y] %.3f rms %.3f' % (y.mean(), np.sqrt((y ** 2).mean())), flush=True)
