"""Create the fixed local validation sets: held-out-week SA backgrounds; 'shared' uses all VTUAD clips,
'newclips' uses only VTUAD val+test recordings (pessimistic bound if the test used unseen clips)."""
import numpy as np, pandas as pd
from simulate3 import *
meta = pd.read_parquet(ROOT / 'bg2_meta.parquet')
print('held-out week windows', week_holdout(meta).mean())
bg = backgrounds(select=lambda m: week_holdout(m))
for pool, which in (('shared', 'all'), ('newclips', 'val')):
    vessel, ctrl = clip_banks(which)
    print(pool, 'vessel', len(vessel.valid_clips), 'ctrl short', len(ctrl['short'].valid_clips), 'long', len(ctrl['long'].valid_clips), 'chunk', len(ctrl['chunk'].valid_clips))
    for i, (name, kw) in enumerate(LOCALVAL.items()):
        if (ROOT / 'localval' / f'{pool}_{name}.npz').exists():
            continue
        X, y, _, pres = simulate3(np.random.default_rng(1000 + i), bg, vessel, ctrl, 6000, **{**BASE, **kw})
        f = ROOT / 'localval' / f'{pool}_{name}.npz'
        if f.exists():
            continue                                                  # sets are fixed once written
        np.savez_compressed(f, X=X, y=y, pres=pres)
        print(' ', name, len(y), 'E[y] %.3f rms %.3f' % (y.mean(), np.sqrt((y ** 2).mean())), flush=True)

# second-generation sets: held-out weeks, all clips
vessel, ctrl = clip_banks('all')
for i, (name, kw) in enumerate(R2SETS.items()):
    f = ROOT / 'localval' / f'{name}.npz'
    if f.exists():
        continue
    X, y, _, pres = simulate3(np.random.default_rng(2000 + i), bg, vessel, ctrl, 8000, **{**R2, **kw})
    np.savez_compressed(f, X=X, y=y, pres=pres)
    print(' ', name, len(y), 'E[y] %.3f rms %.3f' % (y.mean(), np.sqrt((y ** 2).mean())), flush=True)
