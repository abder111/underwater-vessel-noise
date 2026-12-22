"""Compliance check: the clip-identity heads are training-only auxiliary outputs. Replace them with heads that output zeros and
confirm the share and presence predictions are bit-identical. Local simulated windows only (no Test.csv)."""
import numpy as np, sys, torch, torch.nn as nn, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '.')
from local_score import load_model, predict
z = np.load('localval/r5_clock.npz'); X = z['X'][:3000]
class Zero(nn.Module):
    def __init__(self, k): super().__init__(); self.k = k
    def forward(self, x): return torch.zeros(x.shape[0], self.k, device=x.device)
for tag in ['v17', 't2', 'v15', 'v14', 'v15c', 't1']:
    ma = load_model(tag); a = predict(ma, X)
    m = ma[0]; m.idv = Zero(m.idv[-1].out_features); m.idc = Zero(m.idc[-1].out_features)
    b = predict((m, ma[1], ma[2]), X)
    print(f'{tag:5s} identity heads removed: share max diff {np.abs(a["s"] - b["s"]).max():.2e}, presence max diff {np.abs(a["p"] - b["p"]).max():.2e}')
