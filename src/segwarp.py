"""Segment-level placement of VTUAD references.

The banks keep 2 s segment band powers. Here the time trajectory is varied on that 2 s grid (stretch, reversal,
sub-minute phase) and only then averaged into minutes, as if the audio itself had been re-timed before the
minute-band conversion. The older minute-level placement interpolates whole minutes instead, which is smoother.

place_reference_seg has the same interface and outputs as simulate.place_reference (linear power, n x 15 x 25)
and sets bank.last_clip to the same clip indices, so identity labels stay aligned with the ReferenceBank.
"""
import numpy as np
from simulate import W, NB


class SegBank:
    """Per-clip 2 s segment powers in the clip order of a ReferenceBank built with the same npz/index/selection."""

    def __init__(self, ref_bank, npz_path):
        z = np.load(npz_path)
        seg, lengths = z['seg'].astype(np.float32), z['lengths']
        offs = np.concatenate([[0], np.cumsum(lengths)])
        rows = ref_bank.index_rows
        self.S = [seg[offs[i]:offs[i + 1]] for i in rows]
        self.valid_clips = ref_bank.valid_clips


def place_reference_seg(rng, ref_bank, sbank, n, stretch=(0.7, 2.0), p_stretch=0.3, p_reverse=0.3, p_cpa=0.0, p_full=0.0,
                        full_span=(15.0, 40.0), **_):
    clip = sbank.valid_clips[rng.integers(0, len(sbank.valid_clips), size=n)]
    ref_bank.last_clip = clip
    s = np.where(rng.random(n) < p_stretch, np.exp(rng.uniform(np.log(stretch[0]), np.log(stretch[1]), n)), 1.0)
    full = rng.random(n) < p_full
    span = rng.uniform(full_span[0], full_span[1], n)
    rev = rng.random(n) < p_reverse
    phase = rng.integers(0, 30, n)
    cpa = rng.random(n) < p_cpa
    R = np.zeros((n, W, NB))
    for i in range(n):
        S = sbank.S[clip[i]]
        ns = len(S)
        si = span[i] * 30.0 / ns if full[i] else s[i]
        n_new = max(int(ns * si), 1)
        src = np.clip((np.arange(n_new) + 0.5) / si - 0.5, 0, ns - 1)
        i0 = np.floor(src).astype(int); fr = (src - i0)[:, None]; i1 = np.minimum(i0 + 1, ns - 1)
        Sa = (1 - fr) * S[i0] + fr * S[i1]
        if rev[i]:
            Sa = Sa[::-1]
        ph = int(phase[i]) if n_new - phase[i] >= 30 else 0
        m = (n_new - ph) // 30
        if m >= 1:
            Mn = Sa[ph:ph + 30 * m].reshape(m, 30, NB).mean(1)
        else:
            Mn = Sa.sum(0, keepdims=True) / 30.0
            m = 1
        if cpa[i]:
            spec = Mn.mean(0)
            t0 = rng.uniform(-3, W + 2)
            tau = np.exp(rng.uniform(np.log(0.4), np.log(6.0)))
            env = 1.0 / (1.0 + ((np.arange(W) - t0) / tau) ** 2)
            R[i] = spec[None, :] * env[:, None]
            continue
        if full[i] and m >= W:
            o = -int(np.floor(rng.random() * (m - W + 1)))
        elif m <= W and rng.random() < 0.7:
            o = int(np.floor(rng.random() * (W - m + 1)))
        else:
            o = int(np.floor(-(m - 1) + rng.random() * (W - 1 + m)))
        k = np.arange(W)
        pos = k - o
        ok = (pos >= 0) & (pos < m)
        R[i, ok] = Mn[pos[ok]]
    return np.nan_to_num(R)
