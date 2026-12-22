"""ShareNetT: the same inputs and outputs as ShareNet4, but tokens are the 25 frequency bands (each carrying its 15-minute
sequences) instead of the 15 minutes. A different inductive bias for ensemble diversity; trains with loss4."""
import torch
import torch.nn as nn
from model import W, NB
from model3 import prepare3  # noqa: F401  (same feature preparation)

NF = 4  # per-cell feature planes at the start of feats: rel, snr, lvl, D (each NB wide)


class ShareNetT(nn.Module):
    def __init__(self, d=256, layers=8, heads=8, ff=None, drop=0.05, n_vid=488, n_cid=39):
        super().__init__()
        ff = ff or 3 * d
        # band token: its 15-minute sequences of the 4 cell features + its median level (5 x W) + 3 per-band global features
        self.inp = nn.Sequential(nn.Linear(5 * W + 3, d), nn.GELU(), nn.Linear(d, d))
        # global token: per-minute scalars (4 x W) + 3 window scalars
        self.ginp = nn.Sequential(nn.Linear(4 * W + 3, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.randn(1, NB + 1, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True, norm_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.cell = nn.Linear(d, 2 * W)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2))
        self.idv = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, n_vid))
        self.idc = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, n_cid))

    def forward(self, feats, glob, obs, w):
        n = feats.shape[0]
        cellf = feats[:, :, :5 * NB].reshape(n, W, 5, NB).permute(0, 3, 2, 1).reshape(n, NB, 5 * W)   # (n, NB, 5*W)
        gband = glob[:, :3 * NB].reshape(n, 3, NB).permute(0, 2, 1)                                       # (n, NB, 3)
        tok = torch.cat([cellf, gband], 2)
        mins = feats[:, :, 5 * NB:].permute(0, 2, 1).reshape(n, 4 * W)
        g = torch.cat([mins, glob[:, 3 * NB:]], 1)
        h = torch.cat([self.ginp(g)[:, None], self.inp(tok)], 1) + self.pos
        h = self.norm(self.enc(h))
        c = self.cell(h[:, 1:]).reshape(n, NB, 2, W).permute(0, 2, 3, 1)                                 # (n, 2, W, NB)
        cell_logit, cell_c = c[:, 0], c[:, 1]
        f = torch.sigmoid(cell_logit) * obs.float().unsqueeze(-1)
        share_mask = (f * w).sum((1, 2)) / w.sum((1, 2)).clamp_min(1e-12)
        z = torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)
        out = self.head(z)
        return dict(cell_logit=cell_logit, cell_c=cell_c, f=f, share_mask=share_mask, share_direct=torch.sigmoid(out[:, 0]),
                    presence_logit=out[:, 1], id_v=self.idv(z), id_c=self.idc(z))
