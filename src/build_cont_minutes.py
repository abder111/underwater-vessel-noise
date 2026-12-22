"""Build vtuad_minutes_cont.npz: same clips and order as vtuad_minutes.npz, but the 'wrap' vessel clips with a downloaded container
use the whole recording (strict interval + extension). Also writes vtuad_ext.npz: the extensions alone. Containers are 96.33 dB above strict."""
import glob, numpy as np, pandas as pd
SCALE = 65536. ** 2
meta = pd.read_csv('../external/vtuad/metadata.csv'); meta['file'] = meta['path'].str.split('/').str[-1]; meta['folder'] = meta['path'].str.split('/').str[-2]
wrapid = set(pd.read_csv('../external/vtuad/wrap.csv').clip_uid)
z = np.load('vtuad_minutes.npz'); si = pd.read_csv('vtuad_minutes_index.csv'); o = np.r_[0, np.cumsum(z['lengths'])]
cont = {}; bgw = set()
for f in sorted(glob.glob('vtuad_cont_*.npz')):
    cls = f[len('vtuad_cont_'):-4]
    c = np.load(f); ix = pd.read_csv(f.replace('.npz', '_index.csv')); co = np.r_[0, np.cumsum(c['lengths'])]
    for k, r in enumerate(ix.itertuples()):
        m = meta[(meta.file == r.file) & (meta.label == cls) & (meta.folder == 'vessel')]
        if len(m) and m.iloc[0].clip_uid in wrapid:
            cont[r.file] = c['seg'][co[k]:co[k + 1]].astype(np.float64) / SCALE
            if cls == 'background': bgw.add(r.file)
parts, ext, names, worst = [], [], [], 0.
for k, r in enumerate(si.itertuples()):
    s = z['seg'][o[k]:o[k + 1]]
    if r.kind == 'vessel' and r.file in cont:
        c = cont[r.file]; n = len(s)
        worst = max(worst, float(np.abs(10 * np.log10(c[:n] + 1e-30) - 10 * np.log10(s + 1e-30)).mean()))
        parts.append(c.astype(np.float32))
        if r.file not in bgw:                     # extensions of vessel clips only: these are the passages of r3_ext
            ext.append(c[n:].astype(np.float32)); names.append(r.file)
    else:
        parts.append(s)
np.savez('vtuad_minutes_cont.npz', seg=np.concatenate(parts), lengths=np.array([len(x) for x in parts]))
np.savez('vtuad_ext.npz', seg=np.concatenate(ext), lengths=np.array([len(x) for x in ext]))
pd.DataFrame({'kind': 'vessel', 'file': names}).to_csv('vtuad_ext_index.csv', index=False)
print('background wrap clips', len(bgw), '| wrap vessel clips with container', len(names), 'of', len([u for u in wrapid if meta.set_index('clip_uid').loc[u, 'label'] != 'background']), '| extra minutes', round(sum(map(len, ext)) / 30, 1), '| worst head mismatch dB', round(worst, 3))
