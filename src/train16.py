"""Train ShareNet4 on the updated recipe; monitored with the fixed local score (r2 sets).
--val 1 excludes the held-out weeks; --val 0 trains on everything and predicts Test.csv at the end (inference only)."""
import argparse, copy, json, os, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from model4 import ShareNet4, prepare3 as prepare, loss4
from simulate5 import ROOT, simulate5 as simulate3, clip_banks, backgrounds, week_holdout

p = argparse.ArgumentParser()
p.add_argument('--val', type=int, default=1)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--epochs', type=int, default=45)
p.add_argument('--per_epoch', type=int, default=98304)
p.add_argument('--bs', type=int, default=512)
p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--d', type=int, default=192)
p.add_argument('--layers', type=int, default=6)
p.add_argument('--drop', type=float, default=.1)
p.add_argument('--p_zero', type=float, default=.35)
p.add_argument('--p_ctrl', type=float, default=.93)
p.add_argument('--p_ctrl_pos', type=float, default=.75)
p.add_argument('--snr_lo', type=float, default=-38.)
p.add_argument('--snr_hi', type=float, default=10.)
p.add_argument('--cs_lo', type=float, default=.03)
p.add_argument('--cs_hi', type=float, default=.75)
p.add_argument('--p_cpa', type=float, default=.2)
p.add_argument('--p_full', type=float, default=.2)
p.add_argument('--p_stretch', type=float, default=.35)
p.add_argument('--stretch_hi', type=float, default=2.5)
p.add_argument('--tilt', type=float, default=10.)
p.add_argument('--wiggle', type=float, default=3.5)
p.add_argument('--p_big_tilt', type=float, default=.15)
p.add_argument('--rough_p', type=float, default=.5)
p.add_argument('--rough_max', type=float, default=1.)
p.add_argument('--graft_p', type=float, default=.1)
p.add_argument('--bg_tilt', type=float, default=2.)
p.add_argument('--bg_ripple', type=float, default=1.)
p.add_argument('--ctrl_mix', default='.5,.3,.2')
p.add_argument('--cell_jit_max', type=float, default=.5)
p.add_argument('--id_w', type=float, default=.3)
p.add_argument('--cc_w', type=float, default=.15)
p.add_argument('--every', type=int, default=5)
p.add_argument('--ema', type=float, default=.999)
p.add_argument('--p_cont', type=float, default=.7)
p.add_argument('--predict', type=int, default=0)
p.add_argument('--law', default='.45,.4,.15')   # strong+faint with exact share, strong+faint without, old uniform-in-dB law
p.add_argument('--tiny_p', type=float, default=.5)
p.add_argument('--tiny_lo', type=float, default=-42.)
p.add_argument('--tiny_hi', type=float, default=-24.)
p.add_argument('--tag', default='run')
p.add_argument('--resume', type=int, default=1)
p.add_argument('--init', default='')               # start from runs/<init>/model.pt (fine-tuning)
p.add_argument('--rough_len_max', type=float, default=5.)
p.add_argument('--p_shift', type=float, default=0.)
p.add_argument('--shift_max', type=float, default=0.)
p.add_argument('--p_blur', type=float, default=0.)
p.add_argument('--blur_max', type=float, default=0.)
p.add_argument('--pct_start', type=float, default=.05)
p.add_argument('--p_seg', type=float, default=0.)
p.add_argument('--p_ctrl_faint', type=float, default=-1.)  # <0: same as p_ctrl_pos
p.add_argument('--bg_rough_max', type=float, default=0.)
p.add_argument('--x_level', type=float, default=0.)      # random global dB offset of the whole input (label-invariant)
p.add_argument('--exclude_rec', default='')         # comma-separated recorder substrings left out of training backgrounds (station holdout)
p.add_argument('--bg3_frac', type=float, default=0.)   # share of windows whose background comes from bank 3 (real clock, incl. mostly-blank duty-cycle windows)
p.add_argument('--p_bgmix', type=float, default=0.)
p.add_argument('--arch', default='4')                # '4' minute tokens (ShareNet4), 'T' band tokens (ShareNetT)
p.add_argument('--x_jit_max', type=float, default=0.)   # continue from runs/<tag>/ckpt.pt if it exists (fresh simulation stream)
args = p.parse_args()
subprocess.run(['taskpolicy', '-B', '-p', str(os.getpid())], check=False)
torch.manual_seed(args.seed); np.random.seed(args.seed)
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
vessel, ctrl = clip_banks('all', phases=(0, 5, 10, 15, 20, 25))
vessel2, ctrl2 = clip_banks('all', phases=(0, 5, 10, 15, 20, 25), cont=True)      # wrap clips as whole recordings
EXC = [x for x in args.exclude_rec.split(',') if x]
def _sel(m):
    keep = ~week_holdout(m) if args.val else np.ones(len(m), bool)
    for x in EXC: keep &= ~m['recorder'].str.contains(x, regex=False).to_numpy()
    return keep
bg = backgrounds(select=_sel)
if args.bg3_frac > 0:
    from simulate import BackgroundBank
    bg3 = BackgroundBank(ROOT / 'bg3_grid.npy', ROOT / 'bg3_meta.parquet', select=_sel, exc_soft=1e9, exc_hard=1e9, site_power=0.5)
    print('bank 3 windows', len(bg3.starts), flush=True)
print('training background windows', len(bg.starts), 'excluded', EXC, flush=True)
sim_kw = dict(p_zero=args.p_zero, share=None, snr=(args.snr_lo, args.snr_hi), cshare=(args.cs_lo, args.cs_hi), p_ctrl=args.p_ctrl, p_ctrl_pos=args.p_ctrl_pos,
              p_cpa=args.p_cpa, p_full=args.p_full, p_stretch=args.p_stretch, stretch=(.7, args.stretch_hi), tilt=args.tilt, wiggle=args.wiggle, p_big_tilt=args.p_big_tilt,
              rough_p=args.rough_p, rough_max=args.rough_max, graft_p=args.graft_p, bg_tilt=args.bg_tilt, bg_ripple=args.bg_ripple,
              ctrl_mix=tuple(float(x) for x in args.ctrl_mix.split(',')), return_parts=True, cell_jit_max=args.cell_jit_max,
              rough_len_max=args.rough_len_max, p_shift=args.p_shift, shift_max=args.shift_max, p_blur=args.p_blur, blur_max=args.blur_max, p_seg=args.p_seg,
              p_ctrl_faint=(args.p_ctrl_faint if args.p_ctrl_faint >= 0 else None), bg_rough_max=args.bg_rough_max, p_bgmix=args.p_bgmix)
vals = {f.stem: np.load(f) for f in sorted((ROOT / 'localval').glob('r[245]_*.npz')) if f.stem in ('r2_main', 'r2_rough1', 'r4_main', 'r4_clean', 'r5_clock')} if args.val else {}
if args.val:
    for f in ('S0_r1.0', 'SC_r1.0', 'ZC_r1.0', 'S0_r0.5'):
        vals['p_' + f] = np.load(ROOT / 'pools2' / (f + '.npz'))
print('val sets', list(vals), flush=True)

@torch.no_grad()
def predict(model, X, bs=4096):
    model.eval(); d = prepare(X); o = {'s': [], 'd': [], 'p': []}
    for i in range(0, len(X), bs):
        f, g, ob, w = (torch.from_numpy(d[k][i:i + bs]).to(dev) for k in ('feats', 'glob', 'obs', 'w'))
        r = model(f, g, ob, w)
        o['s'].append(r['share_mask'].cpu().numpy()); o['d'].append(r['share_direct'].cpu().numpy()); o['p'].append(torch.sigmoid(r['presence_logit']).cpu().numpy())
    return {k: np.nan_to_num(np.concatenate(v)) for k, v in o.items()}

def tta(model, X):
    a, b = predict(model, X), predict(model, X[:, ::-1].copy())
    return {k: (a[k] + b[k]) / 2 for k in a}

model = None
opt = sched = None
ck_path = ROOT / 'runs' / args.tag / 'ckpt.pt'
ck = torch.load(ck_path, map_location='cpu', weights_only=False) if args.resume and ck_path.exists() else None
start = ck['ep'] + 1 if ck else 0
if ck: print('resuming after pass', ck['ep'], flush=True)
rng = np.random.default_rng(args.seed + 7 * start)
rng_sim = np.random.default_rng(args.seed + 100000 + start)

two = dict(snr=None, tiny_p=args.tiny_p, tiny_snr=(args.tiny_lo, args.tiny_hi))
LAWS = [dict(two, share=(.05, .72), exact=True), dict(two, share=(.05, .85)), {}]
fr = [float(x) for x in args.law.split(',')]

def make_epoch():
    parts = []
    for kw, f in zip(LAWS, fr):
        n = int(args.per_epoch * f); n2 = int(n * args.p_cont)
        for b_, frac_ in ((bg, 1 - args.bg3_frac), (bg3 if args.bg3_frac > 0 else None, args.bg3_frac)):
            if b_ is None or frac_ <= 0: continue
            m1, m2 = int((n - n2) * frac_), int(n2 * frac_)
            if m1: parts.append(simulate3(rng_sim, b_, vessel, ctrl, m1, **{**sim_kw, **kw}))
            if m2: parts.append(simulate3(rng_sim, b_, vessel2, ctrl2, m2, **{**sim_kw, **kw}))
    D = {k: (np.concatenate([q[k] for q in parts]) if isinstance(parts[0][k], np.ndarray) else parts[0][k]) for k in parts[0]}
    if args.x_level > 0:
        D['X'] = (D['X'] + rng_sim.uniform(-args.x_level, args.x_level, (len(D['X']), 1, 1))).astype(np.float32)
    if args.x_jit_max > 0:
        D['X'] = (D['X'] + rng_sim.normal(0, 1, D['X'].shape) * rng_sim.uniform(0, args.x_jit_max, (len(D['X']), 1, 1))).astype(np.float32)
    return D, prepare(D['X'])

pool = ThreadPoolExecutor(1); fut = pool.submit(make_epoch)
for ep in range(start, args.epochs):
    t0 = time.time()
    D, d = fut.result()
    if ep < args.epochs - 1:
        fut = pool.submit(make_epoch)
    if model is None:
        if args.arch == 'T':
            from model6 import ShareNetT
            model = ShareNetT(d=args.d, layers=args.layers, drop=args.drop, n_vid=D['n_vid'], n_cid=D['n_cid']).to(dev)
        else:
            model = ShareNet4(d=args.d, layers=args.layers, drop=args.drop, n_vid=D['n_vid'], n_cid=D['n_cid']).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * (args.per_epoch // args.bs), pct_start=args.pct_start)
        if args.init and not ck:
            model.load_state_dict(torch.load(ROOT / 'runs' / args.init / 'model.pt', map_location=dev)); print('initialised from', args.init, flush=True)
        ema = copy.deepcopy(model); step = 0
        for q in ema.parameters():
            q.requires_grad_(False)
        if ck:
            model.load_state_dict(ck['model']); ema.load_state_dict(ck['ema']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); step = ck['step']
            del ck
    model.train(); perm = rng.permutation(len(D['X'])); agg = []
    for i in range(0, len(perm) - args.bs + 1, args.bs):
        b = perm[i:i + args.bs]
        f, g, ob, w = (torch.from_numpy(d[k][b]).to(dev) for k in ('feats', 'glob', 'obs', 'w'))
        bt = {k: torch.from_numpy(D[k][b]).to(dev) for k in ('y', 'frac', 'pres', 'frac_c', 's_d', 'vid', 'cid')}
        out = model(f, g, ob, w)
        loss, parts = loss4(out, bt, w, args.id_w, args.cc_w)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        step += 1; dec = min(args.ema, (1 + step) / (10 + step))
        with torch.no_grad():
            for qe, q in zip(ema.parameters(), model.parameters()):
                qe.mul_(dec).add_(q, alpha=1 - dec)
        agg.append(parts['mask'])
    msg = f'ep {ep} mse {np.mean(agg):.5f} t {time.time() - t0:.0f}s'
    if vals and (ep % args.every == args.every - 1 or ep == args.epochs - 1):
        ps = []
        for k, z in vals.items():
            r = predict(ema, z['X'])
            sc_ = 1 - np.sqrt(((r['s'] - z['y']) ** 2).mean())
            ps.append(f"{k} {sc_:.4f}" + (f"/{roc_auc_score(z['pres'], r['p']):.3f}" if len(np.unique(z['pres'])) > 1 else ''))
        msg += ' || ' + ' | '.join(ps)
    print(msg, flush=True)
    if ep % 5 == 4:
        cp = ROOT / 'runs' / args.tag; cp.mkdir(parents=True, exist_ok=True)
        torch.save(ema.state_dict(), cp / 'model.pt'); json.dump(vars(args), open(cp / 'args.json', 'w'), indent=1)
        torch.save(dict(ep=ep, step=step, model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sched=sched.state_dict()), str(ck_path) + '.tmp'); os.replace(str(ck_path) + '.tmp', ck_path)
od = ROOT / 'runs' / args.tag; od.mkdir(parents=True, exist_ok=True)
torch.save(ema.state_dict(), od / 'model.pt'); json.dump(vars(args), open(od / 'args.json', 'w'), indent=1)
if args.predict or not args.val:
    test = pd.read_csv(ROOT.parent / 'Test.csv', dtype={'ID': str})
    Xt = test.drop(columns='ID').to_numpy(np.float32).reshape(-1, 15, 25)
    r = tta(ema, Xt)
    np.savez(od / 'test_pred_tta.npz', ID=test['ID'].to_numpy(), share_mask=r['s'], share_direct=r['d'], presence=r['p'])
print('done', flush=True)
