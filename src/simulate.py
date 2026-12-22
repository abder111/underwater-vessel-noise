"""Vectorised simulator of controlled vessel-passage additions.

A sample = real South African background window (15 min x 25 bands, dB, NaN for
missing minutes) + optionally a VTUAD vessel-passage reference converted to
minute band power, with randomised time trajectory, relative channel (spectral
tilt / smooth filter) and energy.  Mixing is done in linear energy, exactly as
the challenge target is defined:

    share = sum_obs(added) / sum_obs(background + added)
"""
import numpy as np
import pandas as pd

W, NB = 15, 25
LOGF = np.log10(10.0 ** (1.5 + 0.1 * np.arange(NB)))  # log10 band centres


class BackgroundBank:
    def __init__(self, grid_path, meta_path, select=None, exc_soft=15.0, exc_hard=25.0,
                 site_power=0.35, include_edge_runs=True):
        self.grid = np.load(grid_path, mmap_mode=None)
        meta = pd.read_parquet(meta_path)
        if select is not None:
            meta = meta.loc[select(meta)].reset_index(drop=True)
        self.meta = meta
        exc = meta['max_exc'].to_numpy()
        # screen extreme natural excursions (recorder glitches / very close passes)
        w = np.where(exc <= exc_soft, 1.0, np.where(exc <= exc_hard, 0.3, 0.02))
        # rebalance sites: site total weight proportional to n_site ** site_power
        n_site = meta.groupby('rec_id')['start'].transform('size').to_numpy()
        w = w * n_site ** (site_power - 1.0)
        self.p = w / w.sum()
        self.starts = meta['start'].to_numpy()

    def sample(self, rng, n):
        idx = rng.choice(len(self.starts), size=n, p=self.p)
        rows = self.starts[idx][:, None] + np.arange(W)[None, :]
        return self.grid[rows].astype(np.float64), idx


class ReferenceBank:
    """VTUAD vessel clips as 2 s segment band power (linear)."""

    def __init__(self, npz_path, index_csv, clip_select=None, phases=(0, 10, 20)):
        z = np.load(npz_path)
        seg, lengths = z['seg'].astype(np.float64), z['lengths']
        idx = pd.read_csv(index_csv)
        offs = np.concatenate([[0], np.cumsum(lengths)])
        keep = np.ones(len(idx), bool) if clip_select is None else clip_select(idx)
        self.index = idx.loc[keep].reset_index(drop=True)
        self.index_rows = np.where(keep)[0]
        mats = {p: [] for p in phases}
        for i in np.where(keep)[0]:
            s = seg[offs[i]:offs[i + 1]]
            for p in phases:
                m = (len(s) - p) // 30
                mats[p].append(s[p:p + 30 * m].reshape(m, 30, NB).mean(1) if m > 0 else np.zeros((0, NB)))
        self.phases = phases
        self.lmax = max(len(m) for p in phases for m in mats[p])
        n = len(self.index)
        self.R = np.zeros((len(phases), n, self.lmax, NB))
        self.L = np.zeros((len(phases), n), int)
        for pi, p in enumerate(phases):
            for i, m in enumerate(mats[p]):
                self.R[pi, i, :len(m)] = m
                self.L[pi, i] = len(m)
        ok = self.L[0] > 0
        self.valid_clips = np.where(ok)[0]


def channel_filter_db(rng, n, tilt=6.0, wiggle=2.0):
    """Random smooth relative-channel response in dB across the 25 bands."""
    x = (LOGF - LOGF.mean()) / (LOGF.max() - LOGF.mean())  # in [-1, 1]
    slope = rng.uniform(-tilt, tilt, size=(n, 1)) * x[None, :]
    curv = rng.uniform(-wiggle, wiggle, size=(n, 1)) * (x[None, :] ** 2 - 1 / 3)
    k = rng.uniform(1.0, 3.0, size=(n, 1))
    ph = rng.uniform(0, 2 * np.pi, size=(n, 1))
    wig = rng.uniform(0, wiggle, size=(n, 1)) * np.sin(k * np.pi * x[None, :] + ph)
    return slope + curv + wig


def place_reference(rng, ref_bank, n, stretch=(0.7, 2.0), p_stretch=0.3, p_reverse=0.3,
                    tilt=6.0, wiggle=2.0, jitter_db=1.0, p_cpa=0.0, p_full=0.0, full_span=(15.0, 40.0)):
    """Draw n references and lay them on the 15-minute grid -> linear power (n,15,25)."""
    nph = len(ref_bank.phases)
    ph = rng.integers(0, nph, size=n)
    clip = ref_bank.valid_clips[rng.integers(0, len(ref_bank.valid_clips), size=n)]
    ref_bank.last_clip = clip
    L = ref_bank.L[ph, clip]
    L = np.maximum(L, 1)
    s = np.where(rng.random(n) < p_stretch, np.exp(rng.uniform(np.log(stretch[0]), np.log(stretch[1]), n)), 1.0)
    Ls = np.maximum(np.round(L * s).astype(int), 1)  # stretched length in minutes
    # offset: window minute k shows reference position (k - o); require overlap >= 1 minute
    lo = -(Ls - 1)
    hi = W - 1
    o = np.floor(lo + rng.random(n) * (hi - lo + 1)).astype(int)
    # bias towards fully-contained placements when the clip fits in the window
    fits = Ls <= W
    o_in = np.floor(rng.random(n) * (W - Ls + 1)).astype(int)
    use_in = fits & (rng.random(n) < 0.7)
    o = np.where(use_in, o_in, o)
    # long passages: the clip is stretched over U(full_span) minutes and covers the whole window
    full = rng.random(n) < p_full
    if full.any():
        span = rng.uniform(full_span[0], full_span[1], n)
        Lf = np.maximum(np.round(span).astype(int), W)
        of = -np.floor(rng.random(n) * (Lf - W + 1)).astype(int)
        Ls = np.where(full, Lf, Ls)
        o = np.where(full, of, o)
    k = np.arange(W)[None, :]
    pos = (k - o[:, None]).astype(np.float64)                      # position in stretched clip
    inside = (pos >= 0) & (pos < Ls[:, None])
    src = (pos + 0.5) * (L[:, None] / Ls[:, None]) - 0.5            # position in original clip
    src = np.clip(src, 0, (L - 1)[:, None])
    rev = rng.random(n) < p_reverse
    src = np.where(rev[:, None], (L - 1)[:, None] - src, src)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, (L - 1)[:, None])
    fr = (src - i0)[:, :, None]
    R0 = ref_bank.R[ph[:, None], clip[:, None], i0]
    R1 = ref_bank.R[ph[:, None], clip[:, None], i1]
    R = (1 - fr) * R0 + fr * R1                                      # (n,15,25)
    R = R * inside[:, :, None]
    # closest-point-of-approach trajectories: clip mean spectrum x 1/(1+((k-t0)/tau)^2)
    cpa = rng.random(n) < p_cpa
    if cpa.any():
        nc = int(cpa.sum())
        Rc = ref_bank.R[ph[cpa], clip[cpa]]                          # (nc,lmax,25)
        spec = Rc.sum(1) / L[cpa][:, None]
        t0 = rng.uniform(-3, W + 2, nc)
        tau = np.exp(rng.uniform(np.log(0.4), np.log(6.0), nc))
        env = 1.0 / (1.0 + ((np.arange(W)[None, :] - t0[:, None]) / tau[:, None]) ** 2)
        R[cpa] = spec[:, None, :] * env[:, :, None]
    # relative channel and small per-minute jitter
    filt = channel_filter_db(rng, n, tilt, wiggle)
    jit = rng.normal(0, jitter_db, size=(n, W, 1))
    R = R * 10.0 ** ((filt[:, None, :] + jit) / 10.0)
    R = np.nan_to_num(R)
    ref_bank.last_info = dict(full=full, cpa=cpa, s=s, Ls=Ls, o=o)
    return R


def simulate(rng, bg_bank, ref_bank, n, p_zero=0.25, snr_db=(-20.0, 12.0),
             p_mask_first=0.42, p_mask_last=0.07, p_mask_mid=0.01,
             stretch=(0.7, 2.0), p_stretch=0.3, p_reverse=0.3,
             tilt=6.0, wiggle=2.0, jitter_db=1.0, p_cpa=0.0, p_multi=0.0):
    """Return mixture dB (n,15,25) with NaN, share (n,), per-cell added fraction (n,15,25)."""
    B, _ = bg_bank.sample(rng, n)
    # extra whole-minute masks, mimicking file-boundary partial minutes
    m_first = rng.random(n) < p_mask_first
    m_last = rng.random(n) < p_mask_last
    B[m_first, 0] = np.nan
    B[m_last, -1] = np.nan
    mid = rng.random((n, W)) < p_mask_mid
    B[mid] = np.nan
    obs = np.isfinite(B[:, :, 0])
    Blin = np.where(np.isfinite(B), 10.0 ** (np.nan_to_num(B) / 10.0), 0.0)

    # ---- reference placement ----
    ref_kw = dict(stretch=stretch, p_stretch=p_stretch, p_reverse=p_reverse, tilt=tilt,
                  wiggle=wiggle, jitter_db=jitter_db, p_cpa=p_cpa)
    R = place_reference(rng, ref_bank, n, **ref_kw)
    if p_multi > 0:
        multi = rng.random(n) < p_multi
        if multi.any():
            R2 = place_reference(rng, ref_bank, int(multi.sum()), **ref_kw)
            s1 = (R[multi] * obs[multi][:, :, None]).sum((1, 2))
            s2 = (R2 * obs[multi][:, :, None]).sum((1, 2))
            a = 10.0 ** (rng.uniform(-10, 3, int(multi.sum())) / 10.0)
            R[multi] = R[multi] + R2 * (a * s1 / np.where(s2 > 0, s2, 1.0))[:, None, None]
    R = R * obs[:, :, None]

    # ---- energy ----
    SB = Blin.sum((1, 2))
    SR = R.sum((1, 2))
    rho = 10.0 ** (rng.uniform(snr_db[0], snr_db[1], n) / 10.0)
    zero = (rng.random(n) < p_zero) | (SR <= 0)
    g = np.where(zero, 0.0, rho * SB / np.where(SR > 0, SR, 1.0))
    A = R * g[:, None, None]
    M = Blin + A
    share = A.sum((1, 2)) / M.sum((1, 2))
    with np.errstate(divide='ignore', invalid='ignore'):
        frac = np.where(M > 0, A / M, 0.0)
        X = np.where(obs[:, :, None], 10.0 * np.log10(M), np.nan)
    return X.astype(np.float32), share.astype(np.float32), frac.astype(np.float32), (~zero).astype(np.float32)
