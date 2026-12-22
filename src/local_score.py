"""The local score: 1-RMSE on the fixed local validation sets, for any trained run (old or new architecture).
Usage: python3 local_score.py tag [tag ...]    Results accumulate in localval/scores.csv.
Columns: scenario score with the mask head; *_dir direct head; *_avg average of both; aucS share rank, aucP presence head."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
ROOT = Path(__file__).resolve().parent
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
LB = {'f1_base': .6639, 'f2_cpa': .6618, 'g2_full': .6836, 'g3_full': .6884, 'a1_full': .6835, 'a2_full': .6614, 'v8_val': .8922}


def load_model(tag):
    r = ROOT / 'runs' / tag
    a = json.load(open(r / 'args.json')) if (r / 'args.json').exists() else json.load(open(r / 'log.json'))['args']
    sd = torch.load(r / 'model.pt', map_location=dev)
    n_ids = sd['idh.2.weight'].shape[0] if 'idh.2.weight' in sd else 0
    if 'idv.0.weight' in sd and sd['inp.0.weight'].shape[1] == 5 * 15 + 3:
        from model6 import ShareNetT as Net, prepare3 as prep
        m = Net(d=a['d'], layers=a['layers'], n_vid=sd['idv.2.weight'].shape[0], n_cid=sd['idc.2.weight'].shape[0])
        kind = 'glob'
    elif 'idv.0.weight' in sd:
        from model4 import ShareNet4 as Net, prepare3 as prep
        m = Net(d=a['d'], layers=a['layers'], n_vid=sd['idv.2.weight'].shape[0], n_cid=sd['idc.2.weight'].shape[0])
        kind = 'glob'
    elif 'ginp.0.weight' in sd:
        if sd['inp.0.weight'].shape[1] == 129:
            from model3 import ShareNet3 as Net, prepare3 as prep
        else:
            from model2 import ShareNet2 as Net, prepare2 as prep
        m = Net(d=a['d'], layers=a['layers'], n_ids=n_ids)
        kind = 'glob'
    else:
        from model import ShareNet as Net, prepare as prep
        m = Net(d=a['d'], layers=a['layers'])
        kind = 'old'
    m = m.to(dev); m.load_state_dict(sd); m.eval()
    return m, prep, kind


@torch.no_grad()
def predict(ma, X, bs=4096):
    m, prep, kind = ma
    out = {'s': 0, 'd': 0, 'p': 0}
    for XX in (X, X[:, ::-1].copy()):
        d = prep(XX)
        S, D, P = [], [], []
        for i in range(0, len(X), bs):
            if kind == 'glob':
                f, g, o, w = (torch.from_numpy(d[k][i:i + bs]).to(dev) for k in ('feats', 'glob', 'obs', 'w'))
                r = m(f, g, o, w)
            else:
                f, o, w = (torch.from_numpy(d[k][i:i + bs]).to(dev) for k in ('feats', 'obs', 'w'))
                r = m(f, o, w)
            S.append(np.nan_to_num(r['share_mask'].cpu().numpy())); D.append(np.nan_to_num(r['share_direct'].cpu().numpy()))
            P.append(np.nan_to_num(torch.sigmoid(r['presence_logit']).cpu().numpy()))
        out['s'] = out['s'] + np.concatenate(S) / 2; out['d'] = out['d'] + np.concatenate(D) / 2; out['p'] = out['p'] + np.concatenate(P) / 2
    return out


def rm(a, y):
    return 1 - float(np.sqrt(((np.clip(a, 0, 1) - y) ** 2).mean()))


if __name__ == '__main__':
    subprocess.run(['taskpolicy', '-B', '-p', str(os.getpid())], check=False)
    data = {f.stem: np.load(f) for f in sorted((ROOT / 'localval').glob('*.npz'))}
    rows = []
    for t in sys.argv[1:]:
        ma = load_model(t); row = dict(tag=t, LB=LB.get(t, np.nan))
        for k, z in data.items():
            r = predict(ma, z['X'])
            row[k] = rm(r['s'], z['y']); row[k + '_dir'] = rm(r['d'], z['y']); row[k + '_avg'] = rm((r['s'] + r['d']) / 2, z['y'])
            row[k + '_aucS'] = float(roc_auc_score(z['pres'], r['s'])); row[k + '_aucP'] = float(roc_auc_score(z['pres'], r['p']))
        rows.append(row)
    df = pd.DataFrame(rows)
    r2 = [c for c in ['r2_main', 'r2_clean', 'r2_rough1', 'r2_tilt12', 'r2_native'] if c in df.columns]
    print(df[['tag', 'LB'] + r2 + [c + '_aucP' for c in r2[:1]] + [c + '_aucS' for c in r2[:1]] + [c + '_avg' for c in r2[:1]]].round(4).to_string(index=False))
    f = ROOT / 'localval' / 'scores.csv'
    if f.exists():
        old = pd.read_csv(f); df = pd.concat([old[~old['tag'].isin(df['tag'])], df], ignore_index=True)
    df.to_csv(f, index=False)
