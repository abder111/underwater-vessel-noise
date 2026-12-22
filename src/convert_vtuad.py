"""Convert VTUAD strict-interval WAV clips into minute-level band power.

Uses the reference conversion from the challenge starter notebook: non-overlapping
2 s Hann-windowed periodograms integrated over the 25 deci-decade bands.  We keep
the 2 s segment powers so minute boundaries can be re-drawn at different offsets
during augmentation; minute power = mean of 30 consecutive segments.

Usage: python3 -I convert_vtuad.py <wav_root> <metadata.csv> <out.npz>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import periodogram

wav_root, meta_path, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))


def segment_band_power(samples, fs):
    seg = int(2 * fs)
    n = samples.size // seg
    segments = samples[:n * seg].reshape(n, seg)
    freq, psd = periodogram(segments, fs=fs, window='hann', detrend='constant',
                            return_onesided=True, scaling='density', axis=1)
    df = freq[1] - freq[0]
    power = np.full((n, 25), np.nan)
    for b, c in enumerate(CENTRES):
        lo, hi = c / 10 ** 0.05, c * 10 ** 0.05
        bins = (freq >= lo) & (freq < hi)
        if hi <= fs / 2 and bins.any():
            power[:, b] = psd[:, bins].sum(axis=1) * df
    return power


meta = pd.read_csv(meta_path)
uid_by_path = {}
for r in meta.itertuples():
    uid_by_path[(r.label == 'background', Path(r.path).name)] = r

wavs = sorted(wav_root.rglob('*.wav'))
print('wav files', len(wavs))
records, seg_powers = [], []
for i, p in enumerate(wavs):
    is_bg = p.parent.name == 'background'
    fs, x = wavfile.read(p)
    if x.ndim > 1:
        x = x[:, 0]
    x = x.astype(np.float64)
    if np.issubdtype(np.asarray(x).dtype, np.integer):
        pass
    sp = segment_band_power(x, fs)
    seg_powers.append(sp.astype(np.float32))
    records.append(dict(kind='background' if is_bg else 'vessel', file=p.name, fs=fs,
                        n_samples=x.size, n_seg=len(sp)))
    if i % 50 == 0:
        print(i, p, fs, x.size / fs, sp.shape, flush=True)

rec = pd.DataFrame(records)
lengths = np.array([len(s) for s in seg_powers])
np.savez_compressed(out_path, seg=np.concatenate(seg_powers), lengths=lengths)
rec.to_csv(str(out_path).replace('.npz', '_index.csv'), index=False)
print(rec.groupby('kind').agg(n=('file', 'size'), dur_min=('n_samples', lambda s: (s / 32000 / 60).median())))
