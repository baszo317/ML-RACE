r"""feat22b.py -- 第二批 11 個候選 feature（個股期貨價差的其他算法、美股和日韓個股的連動等）。sel_69 沒有用到，但 feat22c.py 會用 asia()。
build(cut) 的規則和 feat22.py 一樣：row D 的值在 D 的 09:00 以前就知道"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import glob, sys, numpy as np, pandas as pd
sys.dont_write_bytecode = True; sys.path.insert(0, ROOT + '/v22')
import raw22 as W, feat22 as F1
NAMES = ['basis_z', 'basis_sec', 'basis_ewm', 'us_e_long', 'us_e_res', 'asia_e', 'asia_gap', 'lead_e', 'state_e', 'roe', 'own9']
LAM = dict.fromkeys(['us_e_long', 'us_e_res', 'asia_e', 'lead_e', 'state_e'], 1e6) | {'asia_gap': 5000., 'own9': 3.}      # 收縮強度：只用 2012-2014 決定


def asia(cal, cut=None):
    """兩種：今天的開盤相對前一次收盤（台北 08:00 知道），和前一個台股交易日以來的收盤報酬（昨天下午知道）"""
    G, H = {}, {}
    for f in sorted(glob.glob(f'{W.X}/asia/*.parquet')):
        d = pd.read_parquet(f, columns=['date', 'open', 'close', 'adjclose']); d['date'] = pd.to_datetime(d.date).astype('datetime64[ns]'); k = os.path.basename(f)[:-8]
        if cut is not None: d = d[d.date <= cut].copy(); d.loc[d.date == cut, ['close', 'adjclose']] = np.nan      # 今天只知道開盤價
        d = d.drop_duplicates('date').set_index('date').sort_index(); adj = (d.adjclose / d.close).ffill(); o, c = np.log(d.open.where(d.open > 0) * adj), np.log(d.close.where(d.close > 0) * adj)
        if d.close.notna().sum() < 2: G[k] = H[k] = pd.Series(0., index=cal); continue
        i = d.index.searchsorted(cal) - 1; cf = c.ffill().to_numpy(); last = np.where(i >= 0, cf[np.maximum(i, 0)], np.nan); G[k] = pd.Series(o.reindex(cal).to_numpy() - last, index=cal).clip(-.12, .12).fillna(0); H[k] = pd.Series(last, index=cal).diff().clip(-.2, .2).fillna(0)
    return pd.DataFrame(G), pd.DataFrame(H)


def states(R, cut=None):
    cal = R['cal']; U = F1.us(cal, cut); G, H = asia(cal, cut); nt, e = R['nt'].sub(R['nt'].mean(axis=1), axis=0), R['e']; q = lambda z, p: z.clip(-.05, .05).shift(1).fillna(0).add_prefix(p); lead = pd.concat([q(e, 'e'), q(nt, 'n')], axis=1)      # noqa: E731
    res = U.sub(U['SPY'], axis=0); return dict(us=U, res=res, asia=pd.concat([G.add_prefix('g'), H.add_prefix('h')], axis=1), lead=lead), nt.clip(-.05, .05), e.clip(-.05, .05)


def own9(R, lam):
    q = lambda k: (R[f'{k}_buy'] - R[f'{k}_sell']) / R['V']; nt = R['nt'].sub(R['nt'].mean(axis=1), axis=0); rk = lambda z: (z.rank(axis=1, pct=True) - .5).fillna(0).to_numpy()      # noqa: E731
    X = np.stack([rk(z.shift(1)) for z in (q('f'), q('t'), q('d'), q('h'), nt, R['r'], R['cc'], R['cc'].rolling(5, min_periods=3).sum(), (R['H'] - R['Lo']) / R['Cl'])], 2); y = rk(R['e']); cal = R['cal']; a = cal.searchsorted(pd.Timestamp('2012-06-01')); n, m, p = X.shape; out = np.full((n, m), np.nan)
    A, b, Ai, bi = np.zeros((p, p)), np.zeros(p), np.zeros((m, p, p)), np.zeros((m, p))
    for t in range(a, n):
        if t >= a + 120: g = np.linalg.solve(A + 10 * np.eye(p), b); r = bi - Ai @ g; out[t] = (X[t] * np.linalg.solve(Ai + lam * np.eye(p), r[:, :, None])[:, :, 0]).sum(1)
        A += X[t].T @ X[t]; b += X[t].T @ y[t]; Ai += X[t][:, :, None] * X[t][:, None, :]; bi += X[t] * y[t][:, None]
    return pd.DataFrame(out, index=cal, columns=W.IDS)


def build(cut=None):
    if cut is not None: cut = pd.Timestamp(cut)
    R = W.load(cut, need=('inst', 'per', 'ssf')); cal = R['cal']; cal = cal.append(pd.DatetimeIndex([cut if cut is not None else cal[-1] + pd.Timedelta(days=1)])); R = {k: (cal if k == 'cal' else v.reindex(cal)) for k, v in R.items()}
    mean = lambda z, k, m=None: z.rolling(k, min_periods=m or max(3, k // 2)).mean(); bs = R['fpx'] / R['Cl'] - 1; bs = bs.where(bs.abs() < .1); rel = bs - mean(bs, 20); G = {}      # noqa: E731
    G['basis_z'] = rel / rel.rolling(60, min_periods=20).std().clip(lower=2e-4); G['basis_ewm'] = rel.ewm(halflife=1, min_periods=1).mean()
    inf = pd.read_csv(ROOT + '/race ver/race_std/ext/finmind/TaiwanStockInfo.csv', dtype=str); inf = inf[inf.stock_id.isin(W.IDS) & ~inf.industry_category.isin(['電子工業', '其他', '所有證券'])].drop_duplicates('stock_id').set_index('stock_id').industry_category.reindex(W.IDS).fillna('x'); x = rel.clip(-.02, .02); sec = pd.DataFrame(np.nan, index=cal, columns=W.IDS)
    for s in W.IDS:
        p = [k for k in W.IDS if inf[k] == inf[s] and k != s]; p = p if len(p) >= 3 and inf[s] != 'x' else [k for k in W.IDS if k != s]; sec[s] = x[p].mean(axis=1)
    G['basis_sec'] = sec; bp, ep = 1 / R['PBR'].where(R['PBR'] > 0), (1 / R['PER'].where(R['PER'] > 0)).fillna(0).where(R['PBR'].notna()); G['roe'] = ep / bp; F = {k: v.shift(1) for k, v in G.items()}
    S, nt, e = states(R, cut); r = F1.roll_ridge
    F['us_e_long'] = r(S['us'], e, LAM['us_e_long'], 1000); F['us_e_res'] = r(S['res'], e, LAM['us_e_res']); F['asia_e'] = r(S['asia'], e, LAM['asia_e']); F['asia_gap'] = r(S['asia'], nt, LAM['asia_gap']); F['lead_e'] = r(S['lead'], e, LAM['lead_e']); F['state_e'] = r(pd.concat([S['us'].add_prefix('u'), S['asia'], S['lead']], axis=1), e, LAM['state_e'])
    F['own9'] = own9(R, LAM['own9']); return {k: F[k].astype(np.float32) for k in NAMES}


if __name__ == '__main__':
    import time, pickle; t = time.time(); F = build(); os.makedirs(ROOT + '/v22/cache', exist_ok=True); pickle.dump(F, open(ROOT + '/v22/cache/feat22b.pkl', 'wb')); print(f'{time.time() - t:.0f}s, {len(F)} features')
