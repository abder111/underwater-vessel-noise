"""ShareNet v2: adds an explicit estimate of the added component's spectrum.

Per cell: floor = 25th percentile of the band over the window; excess = max(E - floor, 0).
The excess in dB, relative to the window's total excess, is a gain-free estimate of the added spectrum --
what a model needs to recognise a specific VTUAD recording under unknown gain and background.
"""
import numpy as np
import torch
import torch.nn as nn
from model import W, NB, loss_fn  # noqa: F401


def _nanq(X, q, obs):
    """Fast nan-quantile over minutes for whole-minute missingness (linear interpolation, same as numpy)."""
    S = np.sort(X, axis=1)                      # NaNs sort last
    n = obs.sum(1)
    pos = q * np.maximum(n - 1, 0)
    lo = np.floor(pos).astype(int); hi = np.ceil(pos).astype(int)
    idx = np.arange(len(X))
    r = S[idx, lo] + (S[idx, hi] - S[idx, lo]) * (pos - lo)[:, None]
    r[n == 0] = np.nan
    return r


def prepare2(X):
    X = X.astype(np.float64)
    obs = np.isfinite(X[:, :, 0])
    with np.errstate(all='ignore'):
        med = _nanq(X, .5, obs)
        q25 = _nanq(X, .25, obs)
        lin = np.where(np.isfinite(X), 10 ** (X / 10), 0.0)
        flin = 10 ** (q25 / 10)
        ex = np.maximum(lin - flin[:, None, :], 0.0) * obs[:, :, None]
        snr = 10 * np.log10(ex / flin[:, None, :] + 0.01)                     # per-cell excess over floor, dB
        tot_ex = ex.sum((1, 2), keepdims=True)
        lvl = 10 * np.log10(ex + 1e-3 * flin[:, None, :]) - 10 * np.log10(tot_ex + 1e-12)   # gain-free added-spectrum estimate
        Ex = ex.sum(1)
        ex_spec = 10 * np.log10(Ex + 1e-3 * flin) - 10 * np.log10(Ex.sum(1, keepdims=True) + 1e-12)
        tot = 10 * np.log10(np.nansum(lin, axis=2)); tot[~obs] = np.nan
        tmed = np.nanmedian(tot, axis=1, keepdims=True)
        xmax = np.nanmax(X, axis=(1, 2), keepdims=True)
        wlin = np.where(np.isfinite(X), 10 ** ((X - xmax) / 10), 0.0)
        share_ex = (ex.sum((1, 2)) / np.maximum(lin.sum((1, 2)), 1e-30))[:, None]
    med = np.where(np.isfinite(med), med, 80.0); q25 = np.where(np.isfinite(q25), q25, 80.0)
    rel = np.where(np.isfinite(X), X - med[:, None, :], 0.0)
    trel = np.where(obs, tot - tmed, 0.0)
    fshape = q25 - q25.mean(1, keepdims=True)
    tok = np.concatenate([rel / 10, np.where(obs[:, :, None], snr, 0.0) / 10, np.where(obs[:, :, None], lvl, -30.0) / 10 + 1,
                          np.repeat(((med - 80) / 15)[:, None, :], W, 1), (trel / 10)[:, :, None], obs[:, :, None].astype(np.float64),
                          np.repeat(((tmed - 100) / 15)[:, :, None], W, 1)], axis=2)
    glob = np.concatenate([np.nan_to_num(ex_spec, nan=-30.0) / 10 + 1, fshape / 15, (q25.mean(1, keepdims=True) - 70) / 15,
                           np.nan_to_num(share_ex), (obs.sum(1, keepdims=True) - 12) / 3], axis=1)
    return dict(feats=np.nan_to_num(tok).astype(np.float32), glob=np.nan_to_num(glob).astype(np.float32), obs=obs, w=wlin.astype(np.float32))


class ShareNet2(nn.Module):
    def __init__(self, d=192, layers=6, heads=8, ff=None, drop=0.1, n_ids=0):
        super().__init__()
        ff = ff or 3 * d
        self.inp = nn.Sequential(nn.Linear(3 * NB + NB + 3, d), nn.GELU(), nn.Linear(d, d))
        self.ginp = nn.Sequential(nn.Linear(2 * NB + 3, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.randn(1, W + 1, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True, norm_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.cell = nn.Linear(d, NB)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2))
        self.idh = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, n_ids)) if n_ids else None

    def forward(self, feats, glob, obs, w):
        n = feats.shape[0]
        h = torch.cat([self.ginp(glob)[:, None], self.inp(feats)], 1) + self.pos
        pad = torch.cat([torch.zeros(n, 1, dtype=torch.bool, device=obs.device), ~obs], 1)
        h = self.norm(self.enc(h, src_key_padding_mask=pad))
        cell_logit = self.cell(h[:, 1:])
        f = torch.sigmoid(cell_logit)
        share_mask = (f * w).sum((1, 2)) / w.sum((1, 2)).clamp_min(1e-12)
        om = obs.float().unsqueeze(-1)
        pooled = (h[:, 1:] * om).sum(1) / om.sum(1).clamp_min(1)
        z = torch.cat([h[:, 0], pooled], 1)
        out = self.head(z)
        r = dict(cell_logit=cell_logit, f=f, share_mask=share_mask, share_direct=torch.sigmoid(out[:, 0]), presence_logit=out[:, 1])
        if self.idh is not None:
            r['id_logits'] = self.idh(z)
        return r
