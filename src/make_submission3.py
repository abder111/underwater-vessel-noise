"""Average test predictions of runs and write a submission.
Usage: python3 make_submission3.py out.csv [--head mask|direct|avg] [--score presence|share] tag [tag ...]"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('tags', nargs='+')
p.add_argument('--head', default='mask'); p.add_argument('--score', default='presence')
a = p.parse_args()
ROOT = Path(__file__).resolve().parent
sample = pd.read_csv(ROOT.parent / 'sample_submission.csv', dtype={'ID': str})
S, C = [], []
for t in a.tags:
    z = np.load(ROOT / 'runs' / t / 'test_pred_tta.npz', allow_pickle=True)
    ids = z['ID'].astype(str)
    m, d, pr = (pd.Series(z[k], index=ids).loc[sample['ID']].to_numpy() for k in ('share_mask', 'share_direct', 'presence'))
    S.append({'mask': m, 'direct': d, 'avg': (m + d) / 2}[a.head]); C.append(pr)
sub = sample.copy()
sub['share_added_vessel'] = np.clip(np.mean(S, 0), 0, 1)
sub['score_added_vessel'] = np.clip(np.mean(C, 0) if a.score == 'presence' else sub['share_added_vessel'], 0, 1)
assert sub.columns.tolist() == ['ID', 'share_added_vessel', 'score_added_vessel'] and len(sub) == 1500 and sub['ID'].is_unique
assert np.isfinite(sub.iloc[:, 1:].to_numpy()).all() and ((sub.iloc[:, 1:] >= 0) & (sub.iloc[:, 1:] <= 1)).all().all()
sub.to_csv(a.out, index=False); print('wrote', a.out, a.tags, a.head, a.score)
