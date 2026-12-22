"""Window model: per-minute tokens -> transformer -> per-cell added-energy fraction.

share_mask = sum(f * E) / sum(E) over observed cells, where E is the linear
mixture energy, mirrors the target definition exactly.  A direct share head and
a presence head are trained jointly.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

W, NB = 15, 25


def prepare(X):
    """X: (n,15,25) dB with NaN -> dict of float32 numpy arrays."""
    X = X.astype(np.float64)
    obs = np.isfinite(X[:, :, 0])
    with np.errstate(all='ignore'):
        med = np.nanmedian(X, axis=1)                                 # (n,25)
        tot = 10 * np.log10(np.nansum(10 ** (X / 10), axis=2))         # (n,15)
        tot[~obs] = np.nan
        tmed = np.nanmedian(tot, axis=1, keepdims=True)
        xmax = np.nanmax(X, axis=(1, 2), keepdims=True)
        wlin = np.where(np.isfinite(X), 10 ** ((X - xmax) / 10), 0.0)  # linear energy weights
    med = np.where(np.isfinite(med), med, 80.0)
    rel = np.where(np.isfinite(X), X - med[:, None, :], 0.0)
    trel = np.where(obs, tot - tmed, 0.0)
    feats = np.concatenate([
        rel / 10.0,
        np.repeat(((med - 80.0) / 15.0)[:, None, :], W, axis=1),
        (trel / 10.0)[:, :, None],
        obs[:, :, None].astype(np.float64),
        np.repeat(((tmed - 100.0) / 15.0)[:, :, None], W, axis=1),
    ], axis=2)
    return dict(feats=feats.astype(np.float32), obs=obs, w=wlin.astype(np.float32))


class ShareNet(nn.Module):
    def __init__(self, d=128, layers=4, heads=4, ff=256, drop=0.1):
        super().__init__()
        in_dim = NB + NB + 3
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.randn(1, W + 1, d) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True, norm_first=True,
                                         activation='gelu')
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d)
        self.cell = nn.Linear(d, NB)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2))

    def forward(self, feats, obs, w):
        n = feats.shape[0]
        h = self.inp(feats)
        h = torch.cat([self.cls.expand(n, -1, -1), h], 1) + self.pos
        pad = torch.cat([torch.zeros(n, 1, dtype=torch.bool, device=obs.device), ~obs], 1)
        h = self.norm(self.enc(h, src_key_padding_mask=pad))
        cell_logit = self.cell(h[:, 1:])
        f = torch.sigmoid(cell_logit)
        share_mask = (f * w).sum((1, 2)) / w.sum((1, 2)).clamp_min(1e-12)
        om = obs.float().unsqueeze(-1)
        pooled = (h[:, 1:] * om).sum(1) / om.sum(1).clamp_min(1)
        out = self.head(torch.cat([h[:, 0], pooled], 1))
        share_direct = torch.sigmoid(out[:, 0])
        presence_logit = out[:, 1]
        return dict(cell_logit=cell_logit, f=f, share_mask=share_mask,
                    share_direct=share_direct, presence_logit=presence_logit)


def loss_fn(out, share, frac, present, w, cell_weight=0.3):
    l_mask = F.mse_loss(out['share_mask'], share)
    l_dir = F.mse_loss(out['share_direct'], share)
    bce = F.binary_cross_entropy_with_logits(out['cell_logit'], frac, reduction='none')
    l_cell = (bce * w).sum() / w.sum().clamp_min(1e-12)
    l_pres = F.binary_cross_entropy_with_logits(out['presence_logit'], present)
    return l_mask + l_dir + cell_weight * l_cell + 0.05 * l_pres, dict(
        mask=l_mask.item(), direct=l_dir.item(), cell=l_cell.item(), pres=l_pres.item())
