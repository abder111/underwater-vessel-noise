"""Generator v5 = v4 + segment-level time trajectories (segwarp.py) with probability p_seg.
Generator v4 (= v3 + broader per-band channel perturbations: short-correlation roughness, fractional band shifts, band blur).
Generator v3: SA background + counted VTUAD passage, or + uncounted VTUAD background-labelled control.

Zero-target windows carry a VTUAD clip labelled 'background' (no AIS vessel in range), placed and scaled by the
same law as passages, so neither total energy, a temporal bump nor the ONC recording chain reveals the target:
a model has to recognise the passage itself.
    share = sum_obs(A) / sum_obs(B + A + D),  A = passage (counted), D = control (not counted)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from simulate import BackgroundBank, ReferenceBank, channel_filter_db, place_reference as _place_min, W, NB
from segwarp import SegBank, place_reference_seg

_P_SEG = [0.]


def place_reference(rng, bank, n, **kw):
    p = _P_SEG[0]
    if p <= 0 or not hasattr(bank, 'seg'):
        return _place_min(rng, bank, n, **kw)
    use = rng.random(n) < p
    R = np.zeros((n, W, NB)); clip = np.zeros(n, int)
    if (~use).any():
        R[~use] = _place_min(rng, bank, int((~use).sum()), **kw); clip[~use] = bank.last_clip
    if use.any():
        R[use] = place_reference_seg(rng, bank, bank.seg, int(use.sum()), **kw); clip[use] = bank.last_clip
    bank.last_clip = clip
    return R

ROOT = Path(__file__).resolve().parent
EXT = ROOT.parent / 'external' / 'vtuad'


def clip_tables():
    vm = pd.read_csv(EXT / 'metadata.csv')
    st = pd.read_csv(EXT / 'clip_acoustic_stats.csv').set_index('clip_uid')
    key = [(Path(q).parent.name, Path(q).name) for q in vm['path']]
    return dict(zip(key, vm['label'])), dict(zip(key, st.loc[vm['clip_uid'], 'split']))


class ChunkBank:
    """Long clips cut into overlapping passage-length excerpts; same interface as ReferenceBank."""

    def __init__(self, base, lengths, seed=0):
        rng = np.random.default_rng(seed)
        self.phases = base.phases
        chunks = []
        for c in base.valid_clips:
            Lc = int(base.L[:, c].min())
            s = 0
            while s < Lc - 1:
                L = int(min(rng.choice(lengths), Lc - s))
                chunks.append((c, s, L))
                s += max(1, L // 2)
        self.parent = np.array([c[0] for c in chunks])
        self.lmax = max(c[2] for c in chunks)
        self.R = np.zeros((len(self.phases), len(chunks), self.lmax, NB))
        self.L = np.zeros((len(self.phases), len(chunks)), int)
        for i, (c, s, L) in enumerate(chunks):
            self.R[:, i, :L] = base.R[:, c, s:s + L]
            self.L[:, i] = L
        self.valid_clips = np.arange(len(chunks))


def clip_banks(which='all', phases=(0, 10, 20), cont=False):
    """which: 'all' | 'train' | 'val' (VTUAD's own recording-level split)."""
    lab, spl = clip_tables()
    def sel(folder, want):
        def f(i):
            keys = [(folder, x) for x in i['file']]
            ok = (i['kind'].to_numpy() == folder) & np.array([want(lab.get(k, 'x')) for k in keys])
            s = np.array([spl.get(k, 'train') for k in keys])
            if which == 'train': ok &= s == 'train'
            if which == 'val': ok &= s != 'train'
            return ok
        return f
    VN, VI, BN, BI = ROOT / ('vtuad_minutes_cont.npz' if cont else 'vtuad_minutes.npz'), ROOT / 'vtuad_minutes_index.csv', ROOT / 'vtuad_bg_minutes.npz', ROOT / 'vtuad_bg_minutes_index.csv'
    vessel = ReferenceBank(VN, VI, sel('vessel', lambda l: l != 'background'), phases=phases)
    short = ReferenceBank(VN, VI, sel('vessel', lambda l: l == 'background'), phases=phases)
    long_ = ReferenceBank(BN, BI, sel('background', lambda l: l == 'background'), phases=phases)
    lens = np.clip(vessel.L[0][vessel.valid_clips], 1, 14)
    chunk = ChunkBank(long_, lens)
    vessel.seg = SegBank(vessel, VN); short.seg = SegBank(short, VN); long_.seg = SegBank(long_, BN)
    return vessel, dict(short=short, long=long_, chunk=chunk)


def week_holdout(meta):
    """Interleaved validation blocks: every 5th calendar week of each recorder (like the protected test blocks)."""
    days = (meta['t_start'] - pd.Timestamp('2015-01-01')).dt.days
    return ((days // 7) % 5 == 2).to_numpy()


def backgrounds(select=None, site_power=0.5):
    return BackgroundBank(ROOT / 'bg2_grid.npy', ROOT / 'bg2_meta.parquet', select=select, exc_soft=1e9, exc_hard=1e9, site_power=site_power)


def _smooth_noise(rng, m, length=None):
    """Unit-variance noise across bands; length = correlation length in bands (None/0 = independent per band)."""
    z = rng.normal(0, 1, (m, NB))
    if not length:
        return z
    k = np.exp(-0.5 * (np.arange(-12, 13) / length) ** 2); k /= np.sqrt((k ** 2).sum())
    return np.apply_along_axis(lambda r: np.convolve(r, k, mode='same'), 1, z)


def _smooth_noise_var(rng, m, lengths):
    """Same with a per-sample correlation length (vectorised through the band-distance kernel)."""
    d = np.arange(NB)[None, :, None] - np.arange(NB)[None, None, :]
    K = np.exp(-0.5 * (d / np.maximum(lengths[:, None], 1e-3)) ** 2)
    K = K / np.sqrt((K ** 2).sum(2, keepdims=True))
    return np.einsum('mij,mj->mi', K, rng.normal(0, 1, (m, NB)))


def _rho(rng, n, sh, snr):
    if sh is not None:
        u = rng.uniform(sh[0], sh[1], n)
        return u / (1 - u)
    return 10.0 ** (rng.uniform(snr[0], snr[1], n) / 10.0)


def simulate5(rng, bg, vessel, ctrl, n, p_zero=2/3, share=(.03, .85), snr=None, cshare=None, csnr=None, p_ctrl=.95, p_ctrl_pos=.05,
              ctrl_mix=(.45, .2, .35), p_mask_first=.25, p_mask_last=.25, p_mask_mid=.02, tilt=8., wiggle=3., p_big_tilt=0.2, big_tilt=25., big_wiggle=8.,
              jitter_db=1., p_full=.15, p_cpa=.15, p_stretch=.3, stretch=(.7, 2.), p_reverse=.3, p_multi=.05,
              graft_p=0., graft_snr=(-15., 5.), bg_tilt=0., bg_ripple=0., return_ids=False, rough=0., rough_p=0., rough_max=0., gp_len=None, return_parts=False, cell_jit_max=0., drift=0., cell_jit=0., exact=False, y_beta=None, tiny_p=0., tiny_snr=(-35., -12.), rough_len_max=5., p_shift=0., shift_max=0., p_blur=0., blur_max=0., p_seg=0., p_ctrl_faint=None, bg_rough_max=0., p_bgmix=0.):
    _P_SEG[0] = p_seg
    B, _ = bg.sample(rng, n)
    B[rng.random(n) < p_mask_first, 0] = np.nan
    B[rng.random(n) < p_mask_last, -1] = np.nan
    B[rng.random((n, W)) < p_mask_mid] = np.nan
    obs = np.isfinite(B[:, :, 0])
    Bl = np.where(np.isfinite(B), 10.0 ** (np.nan_to_num(B) / 10.0), 0.0)
    if p_bgmix > 0:                                             # blend with a second real background (any recorder): new, still realistic soundscapes
        on_ = rng.random(n) < p_bgmix
        k_ = int(on_.sum())
        if k_:
            B2_, _ = bg.sample(rng, k_)
            L2_ = np.where(np.isfinite(B2_), 10.0 ** (np.nan_to_num(B2_) / 10.0), 0.0) * obs[on_][:, :, None]
            S1_, S2_ = Bl[on_].sum((1, 2)), L2_.sum((1, 2))
            w_ = rng.uniform(.2, .8, k_)
            ok_ = (S2_ > 0) & (S1_ > 0)
            mix_ = (1 - w_)[:, None, None] * Bl[on_] + (w_ * S1_ / np.where(S2_ > 0, S2_, 1.0))[:, None, None] * L2_
            Bl[on_] = np.where(ok_[:, None, None], mix_, Bl[on_])
    if bg_tilt > 0 or bg_ripple > 0:
        Bl = Bl * 10.0 ** (channel_filter_db(rng, n, bg_tilt, bg_ripple)[:, None, :] / 10.0)
    if bg_rough_max > 0:                                        # per-band offsets of the background (an unseen recorder's response), fixed over the window
        Bl = Bl * 10.0 ** ((rng.normal(0, 1, (n, NB)) * rng.uniform(0, bg_rough_max, (n, 1)))[:, None, :] / 10.0)
    if graft_p > 0:
        on = rng.random(n) < graft_p
        k = int(on.sum())
        if k:
            B2, _ = bg.sample(rng, k)
            L2 = np.where(np.isfinite(B2), 10.0 ** (np.nan_to_num(B2) / 10.0), 0.0)
            t = np.arange(W)[None]
            e = np.exp(-0.5 * ((t - rng.uniform(-1, W, (k, 1))) / rng.uniform(.75, 8., (k, 1))) ** 2)
            L2 = L2 * e[:, :, None] * obs[on][:, :, None]
            S2 = L2.sum((1, 2))
            r2 = 10.0 ** (rng.uniform(graft_snr[0], graft_snr[1], k) / 10.0)
            Bl[on] = Bl[on] + L2 * (r2 * Bl[on].sum((1, 2)) / np.where(S2 > 0, S2, 1.0))[:, None, None]
    SB = Bl.sum((1, 2))
    kw = dict(stretch=stretch, p_stretch=p_stretch, p_reverse=p_reverse, tilt=0., wiggle=0., jitter_db=0., p_cpa=p_cpa, p_full=p_full)

    def channel(R):
        m = len(R)
        big = rng.random((m, 1)) < p_big_tilt
        f = channel_filter_db(rng, m, np.where(big, big_tilt, tilt), np.where(big, big_wiggle, wiggle))
        if rough > 0:                                   # fixed-size channel detail (stress tests)
            f = f + _smooth_noise(rng, m, gp_len) * rough
        if rough_p > 0:                                 # random-size channel detail: per-band up to broad bumps
            on_ = rng.random((m, 1)) < rough_p
            ln = rng.uniform(0., rough_len_max, (m, 1))  # correlation length in bands
            f = f + _smooth_noise_var(rng, m, ln) * rng.uniform(0, rough_max, (m, 1)) * on_
        cj = 0.
        if cell_jit > 0:                                # fixed per-cell noise (stress tests)
            cj = rng.normal(0, cell_jit, (m, W, NB))
        if drift > 0:                                   # channel changing over the window: spectral tilt follows a random slow path
            from simulate import LOGF
            x_ = (LOGF - LOGF.mean()) / (LOGF.max() - LOGF.mean())
            path = np.cumsum(rng.normal(0, 1, (m, W)), axis=1); path = path - path.mean(1, keepdims=True)
            path = path / np.maximum(path.std(1, keepdims=True), 1e-6) * rng.uniform(0, drift, (m, 1))
            cj = cj + path[:, :, None] * x_[None, None, :]
        if cell_jit_max > 0:
            cj = rng.normal(0, 1, (m, W, NB)) * rng.uniform(0, cell_jit_max, (m, 1, 1))
        R = R * 10.0 ** ((f[:, None, :] + rng.normal(0, jitter_db, (m, W, 1)) + cj) / 10.0)
        if p_shift > 0:                                 # fractional shift of the spectrum along the band axis (energy-preserving linear re-binning)
            on_ = rng.random(m) < p_shift
            if on_.any():
                dlt = rng.uniform(-shift_max, shift_max, int(on_.sum()))
                Rs = R[on_]; k0 = np.floor(dlt).astype(int); fr_ = (dlt - k0)[:, None, None]
                def roll(x, k):
                    out = np.zeros_like(x)
                    for i_, kk in enumerate(k):
                        if kk >= 0: out[i_, :, kk:] = x[i_, :, :NB - kk] if kk < NB else 0
                        else: out[i_, :, :NB + kk] = x[i_, :, -kk:]
                    return out
                R[on_] = (1 - fr_) * roll(Rs, k0) + fr_ * roll(Rs, k0 + 1)
        if p_blur > 0:                                  # leakage between neighbouring bands (gaussian kernel, energy-preserving inside the band range)
            on_ = rng.random(m) < p_blur
            if on_.any():
                sg = rng.uniform(0.05, blur_max, int(on_.sum()))
                dd = np.arange(NB)[None, :, None] - np.arange(NB)[None, None, :]
                K = np.exp(-0.5 * (dd / sg[:, None, None]) ** 2); K = K / K.sum(1, keepdims=True)
                R[on_] = np.einsum('mtj,mij->mti', R[on_], K)
        return R

    def scale(R, rho, on):
        R = channel(R) * obs[:, :, None]
        SR = R.sum((1, 2))
        return R * np.where(on & (SR > 0), rho * SB / np.where(SR > 0, SR, 1.0), 0.0)[:, None, None]

    zero = rng.random(n) < p_zero
    R = place_reference(rng, vessel, n, **kw)
    vid = vessel.last_clip.copy()
    if p_multi > 0:
        mu = rng.random(n) < p_multi
        if mu.any():
            R2 = place_reference(rng, vessel, int(mu.sum()), **kw)
            a = 10.0 ** (rng.uniform(-10, 3, int(mu.sum())) / 10.0)
            s1, s2 = R[mu].sum((1, 2)), R2.sum((1, 2))
            R[mu] = R[mu] + R2 * (a * s1 / np.where(s2 > 0, s2, 1.0))[:, None, None]
    rho_a = _rho(rng, n, share, snr)
    if y_beta is not None:
        u_ = np.clip(rng.beta(y_beta[0], y_beta[1], n), 1e-4, .98)
        rho_a = u_ / (1 - u_)
    ti_ = np.zeros(n, bool)
    if tiny_p > 0:
        ti_ = rng.random(n) < tiny_p
        rho_a = np.where(ti_, 10.0 ** (rng.uniform(tiny_snr[0], tiny_snr[1], n) / 10.0), rho_a)
    A = scale(R, rho_a, ~zero) if not exact else None
    on = np.where(zero, rng.random(n) < p_ctrl, rng.random(n) < p_ctrl_pos)
    if p_ctrl_faint is not None:                                # faint (tiny) passages get controls at their own rate
        on = np.where(~zero & ti_, rng.random(n) < p_ctrl_faint, on)
    Rc = np.zeros((n, W, NB))
    n_v, n_s = vessel.R.shape[1], ctrl['short'].R.shape[1]
    cid = np.zeros(n, int)
    u = rng.random(n)
    m = np.asarray(ctrl_mix, float) / np.sum(ctrl_mix)
    for name, sel_ in (('short', u < m[0]), ('long', (u >= m[0]) & (u < m[0] + m[1])), ('chunk', u >= m[0] + m[1])):
        if sel_.any():
            Rc[sel_] = place_reference(rng, ctrl[name], int(sel_.sum()), **kw)
            c_ = ctrl[name].last_clip
            cid[sel_] = {'short': n_v + c_, 'long': n_v + n_s + c_, 'chunk': n_v + n_s + (ctrl['chunk'].parent[c_] if name == 'chunk' else 0)}[name]
    D = scale(Rc, _rho(rng, n, cshare if cshare is not None else share, csnr if csnr is not None else snr), on)
    if exact:                                                   # passage gain solved on the final mixture: y equals the drawn share
        Ra = channel(R) * obs[:, :, None]
        SR_ = Ra.sum((1, 2))
        g_ = np.where(~zero & (SR_ > 0), rho_a * (SB + D.sum((1, 2))) / np.where(SR_ > 0, SR_, 1.0), 0.0)
        A = Ra * g_[:, None, None]
    M = Bl + A + D
    y = A.sum((1, 2)) / M.sum((1, 2))
    with np.errstate(divide='ignore', invalid='ignore'):
        frac = np.where(M > 0, A / M, 0.0)
        X = np.where(obs[:, :, None], 10 * np.log10(np.maximum(M, 1e-30)), np.nan)
    ok = obs.any(1)
    if return_parts:
        n_l = ctrl['long'].R.shape[1]
        with np.errstate(divide='ignore', invalid='ignore'):
            frac_c = np.where(M > 0, D / M, 0.0)
        s_d = D.sum((1, 2)) / M.sum((1, 2))
        vid_ = np.where(zero, n_v, vid)                         # n_v = no passage
        cid_ = np.where(on, cid - n_v, n_s + n_l)               # n_s + n_l = no control
        return dict(X=X[ok].astype(np.float32), y=y[ok].astype(np.float32), frac=frac[ok].astype(np.float32), pres=(~zero)[ok].astype(np.float32),
                    frac_c=frac_c[ok].astype(np.float32), s_d=s_d[ok].astype(np.float32), vid=vid_[ok], cid=cid_[ok], n_vid=n_v + 1, n_cid=n_s + n_l + 1)
    if return_ids:
        n_all = n_v + n_s + ctrl['long'].R.shape[1]
        ids = np.where(zero, np.where(on, cid, n_all), vid)                         # n_all = nothing added
        added = (A.sum((1, 2)) + D.sum((1, 2))) / M.sum((1, 2))
        return (X[ok].astype(np.float32), y[ok].astype(np.float32), frac[ok].astype(np.float32), (~zero)[ok].astype(np.float32),
                ids[ok], added[ok].astype(np.float32), n_all + 1)
    return X[ok].astype(np.float32), y[ok].astype(np.float32), frac[ok].astype(np.float32), (~zero)[ok].astype(np.float32)


# second-generation local validation: recipe that matches all eight public scores (lb_emulator / emulator2)
R2 = dict(p_zero=1/3, share=None, snr=(-35., 9.), cshare=(.05, .7), p_ctrl=.95, p_ctrl_pos=.75, ctrl_mix=(22, 16, 0), tilt=8., wiggle=3., p_big_tilt=0.,
          p_full=.15, p_cpa=.3, p_stretch=.3, stretch=(.7, 2.), p_multi=0.)
R2SETS = {
    'r2_main': dict(rough=.3),
    'r2_clean': dict(),
    'r2_rough1': dict(rough=1.),
    'r2_tilt12': dict(rough=.3, tilt=12., wiggle=4.),
    'r2_native': dict(rough=.3, p_cpa=0., p_full=0.),
}

# third-generation recipe: two groups of passages (strong and almost silent), from the constant baselines and AUCs of submissions (fit_law2.py)
R4 = dict(p_zero=1/3, share=(.05, .7), snr=None, exact=True, tiny_p=.5, tiny_snr=(-40., -25.), cshare=(.05, .7), p_ctrl=.95, p_ctrl_pos=.8, ctrl_mix=(22, 16, 0), tilt=8., wiggle=3., p_big_tilt=0.,
          p_full=.15, p_cpa=.3, p_stretch=.3, stretch=(.7, 2.), p_multi=0.)
R4SETS = {
    'r4_main': dict(rough=.3),
    'r4_clean': dict(),
    'r4_noex': dict(rough=.3, exact=False, share=(.05, .85)),
}

# fixed local validation scenarios (backgrounds always from held-out weeks)
BASE = dict(p_zero=2/3, share=(.05, .7), p_ctrl=1., p_ctrl_pos=0., ctrl_mix=(22, 16, 0), tilt=6., wiggle=2., p_big_tilt=0., p_full=0., p_cpa=0.,
            p_stretch=.3, stretch=(.7, 2.), p_multi=0.)
LOCALVAL = {
    'lb_base': {},                                                # the emulator's centre
    'lb_cpa': dict(p_cpa=.3),                                     # best emulator fit so far
    'lb_short': dict(ctrl_mix=(1, 0, 1)),                         # controls always passage-length
    'lb_tilt': dict(tilt=25., wiggle=8.),                         # large channel reshaping
    'lb_db': dict(share=None, snr=(-10., 5.)),                    # energy uniform in dB
    'plain': dict(p_ctrl=0.),                                     # zero windows without controls
    # stress tests: conditions outside the training generator
    'st_rough2': dict(rough=2.),                                  # non-smooth channel, 2 dB per band
    'st_rough4': dict(rough=4.),
    'st_stretch': dict(p_stretch=1., stretch=(.5, 3.)),           # every clip time-warped, stronger
    'st_jit3': dict(jitter_db=3.),                                # rougher per-minute gain
    'st_cpa': dict(p_cpa=1.),                                     # every clip a smooth envelope over its mean spectrum
    'st_rough05': dict(rough=.5),
    'st_rough1': dict(rough=1.),
    'st_bump2': dict(rough=2., gp_len=3.),                        # 2 dB bumps a few bands wide
    'st_bump4': dict(rough=4., gp_len=3.),
}
