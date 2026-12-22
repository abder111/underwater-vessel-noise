"""ShareNet v4: separates passage and control explicitly.
Extra outputs: per-cell control fraction, passage-clip identity, control-clip identity (auxiliary tasks used in training only)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import W, NB, loss_fn
from model3 import prepare3


class ShareNet4(nn.Module):
    def __init__(self, d=192, layers=6, heads=8, ff=None, drop=0.1, n_vid=488, n_cid=39):
        super().__init__()
        ff = ff or 3 * d
        self.inp = nn.Sequential(nn.Linear(4 * NB + NB + 4, d), nn.GELU(), nn.Linear(d, d))
        self.ginp = nn.Sequential(nn.Linear(3 * NB + 3, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.randn(1, W + 1, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True, norm_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.cell = nn.Linear(d, 2 * NB)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2))
        self.idv = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, n_vid))
        self.idc = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, n_cid))

    def forward(self, feats, glob, obs, w):
        n = feats.shape[0]
        h = torch.cat([self.ginp(glob)[:, None], self.inp(feats)], 1) + self.pos
        pad = torch.cat([torch.zeros(n, 1, dtype=torch.bool, device=obs.device), ~obs], 1)
        h = self.norm(self.enc(h, src_key_padding_mask=pad))
        c = self.cell(h[:, 1:])
        cell_logit, cell_c = c[:, :, :NB], c[:, :, NB:]
        f = torch.sigmoid(cell_logit)
        share_mask = (f * w).sum((1, 2)) / w.sum((1, 2)).clamp_min(1e-12)
        om = obs.float().unsqueeze(-1)
        z = torch.cat([h[:, 0], (h[:, 1:] * om).sum(1) / om.sum(1).clamp_min(1)], 1)
        out = self.head(z)
        return dict(cell_logit=cell_logit, cell_c=cell_c, f=f, share_mask=share_mask, share_direct=torch.sigmoid(out[:, 0]),
                    presence_logit=out[:, 1], id_v=self.idv(z), id_c=self.idc(z))


def loss4(out, b, w, id_w=.3, cc_w=.15):
    """b: dict of tensors y, frac, pres, frac_c, s_d, vid, cid."""
    l, parts = loss_fn(out, b['y'], b['frac'], b['pres'], w)
    bce = F.binary_cross_entropy_with_logits(out['cell_c'], b['frac_c'], reduction='none')
    l = l + cc_w * (bce * w).sum() / w.sum().clamp_min(1e-12)
    wa = torch.where(b['pres'] > 0, b['y'].clamp(.02, 1.).sqrt(), torch.full_like(b['y'], .2))
    wd = torch.where(b['s_d'] > 0, b['s_d'].clamp(.02, 1.).sqrt(), torch.full_like(b['y'], .2))
    cv = F.cross_entropy(out['id_v'], b['vid'], reduction='none')
    cc = F.cross_entropy(out['id_c'], b['cid'], reduction='none')
    l = l + id_w * ((cv * wa).sum() / wa.sum() + (cc * wd).sum() / wd.sum())
    return l, parts
