"""bank 3: like bank 2, but grid windows follow the real clock across duty-cycle gaps (segments split only at gaps > 60 min)
and are kept with >= 1 valid minute, so mostly-blank windows of duty-cycled recorders are included. No consecutive-record windows.

Unscreened bank of real South African background windows (15 positions x 25 bands, dB).

Built only from the released training data and a-priori choices (no test statistics):
  * every recorder is used; no screening of loud or jumpy periods (natural vessels, weather,
    biology and recorder artefacts are all part of "other acoustic activity");
  * a minute is missing (whole row NaN) when dur < 55 s or any of the 25 bands is non-finite;
  * kind 'grid': real 15-minute spans on a 1-minute grid (segments split at gaps > 5 min),
    kept when >= 8 of 15 minutes are valid;
  * kind 'rows': 15 consecutive valid records regardless of time gaps (minute positions are
    window-relative), which also yields windows for duty-cycled recorders.
"""
import numpy as np
import pandas as pd

BANDS = ['31.6', '39.8', '50.1', '63.1', '79.4', '100', '125.9', '158.5', '199.5', '251.2',
         '316.2', '398.1', '501.2', '631', '794.3', '1000', '1258.9', '1584.9', '1995.3',
         '2511.9', '3162.3', '3981.1', '5011.9', '6309.6', '7943.3']
COLS = ['TOL_' + b for b in BANDS]
W = 15
STEP = 3
MIN_VALID_GRID = 1

d = pd.read_parquet('sa_25band.parquet')
d['tm'] = d['t'].dt.floor('min')

grids, meta = [], []
offset = 0


def add_windows(grid, valid, kind, t_of_pos, site, rec_i, rec, min_valid):
    global offset
    n = len(grid)
    if n >= W:
        cs = np.concatenate([[0], np.cumsum(valid)])
        cnt = cs[W:] - cs[:-W]
        s = np.where(cnt >= min_valid)[0]
        s = s[(s % STEP) == 0]
        for si in s:
            span = (t_of_pos[min(si + W - 1, n - 1)] - t_of_pos[si]) / np.timedelta64(1, 'm')
            meta.append((site, rec_i, rec, kind, t_of_pos[si], offset + si, span))
    grids.append(grid)
    offset += n


for rec_i, ((site, rec), g) in enumerate(d.groupby(['site_id', 'recorder'], sort=True)):
    V = g[COLS].to_numpy(np.float32)
    with np.errstate(invalid='ignore'):
        spread = np.nanmax(V, 1) - np.nanmin(V, 1)
    ok = ((g['dur'].to_numpy() >= 55) & np.isfinite(V).all(1) & (V > 0).all(1) & (spread >= 6)
          & (g['file_kind'].to_numpy() == 'MinRes'))
    # one row per minute (prefer a valid, longer row)
    order = np.lexsort((-g['dur'].to_numpy(), ~ok, g['tm'].to_numpy()))
    g, V, ok = g.iloc[order], V[order], ok[order]
    keep = ~g['tm'].duplicated().to_numpy()
    g, V, ok = g.loc[keep], V[keep], ok[keep]
    V = np.where(ok[:, None], V, np.nan).astype(np.float32)
    tm = g['tm'].to_numpy()
    mins = ((tm - tm[0]) / np.timedelta64(1, 'm')).astype(np.int64)
    # --- grid windows ---
    for seg in np.split(np.arange(len(mins)), np.where(np.diff(mins) > 60)[0] + 1):
        if len(seg) < MIN_VALID_GRID:
            continue
        m = mins[seg] - mins[seg[0]]
        n = int(m[-1]) + 1
        grid = np.full((n, 25), np.nan, np.float32)
        grid[m] = V[seg]
        tpos = tm[seg[0]] + np.arange(n) * np.timedelta64(1, 'm')
        add_windows(grid, np.isfinite(grid[:, 0]).astype(np.int32), 'grid', tpos, site, rec_i, rec,
                    MIN_VALID_GRID)
    # --- consecutive-record windows (only adds information where time gaps exist) ---
    gaps = np.diff(mins)
    if False:
        valid_rows = np.where(ok)[0]
        grid = V[valid_rows]
        add_windows(grid, np.ones(len(grid), np.int32), 'rows', tm[valid_rows], site, rec_i, rec, W)

grid = np.concatenate(grids)
meta = pd.DataFrame(meta, columns=['site_id', 'rec_id', 'recorder', 'kind', 't_start', 'start', 'span_min'])
win = grid[meta['start'].to_numpy()[:, None] + np.arange(W)[None, :]]
with np.errstate(all='ignore'):
    tot = 10 * np.log10(np.nansum(10 ** (win.astype(np.float64) / 10), axis=2))
    tot[np.isnan(win).all(2)] = np.nan
    meta['max_exc'] = np.nanmax(tot - np.nanmedian(tot, 1, keepdims=True), 1)
    meta['level'] = np.nanmedian(tot, 1)
    meta['n_valid'] = np.isfinite(win[:, :, 0]).sum(1)
    meta['bandstd'] = np.nanmean(np.nanstd(win, 1), 1)
np.save('bg3_grid.npy', grid)
meta.to_parquet('bg3_meta.parquet')
print('grid', grid.shape, 'windows', len(meta))
print(meta.groupby(['site_id', 'recorder', 'kind']).agg(
    n=('start', 'size'), span=('span_min', 'median'), nval=('n_valid', 'mean'),
    exc50=('max_exc', 'median'), exc95=('max_exc', lambda x: x.quantile(.95)),
    bstd=('bandstd', 'median'), lvl=('level', 'median')).round(1).to_string())
