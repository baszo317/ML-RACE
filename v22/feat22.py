r"""feat22.py -- 第一批 45 個新的候選 feature（收盤時的委託、個股期貨、大額交易人、法人占成交量、評價、借券費率、營收、美股連動、長天期季節性等）。
sel_69 最後用了其中 7 個：basis、basis_rel、cl_side、cl_left、inst_part、ep、dy。
build(cut) 回傳 {名稱: 日期 x 股票}；row D 的值在 D 的 09:00 以前就知道。cut 只給截斷測試用：把日期 >= cut 的原始資料全部丟掉再算，row cut 要和沒有丟的時候一樣。"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import glob, sys, numpy as np, pandas as pd
sys.dont_write_bytecode = True; sys.path.insert(0, ROOT + '/v22')
import raw22 as W
GROUP = dict(K=['cl_imb', 'cl_side', 'cl_left', 'cl_imb5', 'ah_imb', 'ah_left', 'ah_vol'], A=['basis', 'basis_rel', 'ssf_vol', 'ssf_vol_rel', 'oi_chg', 'oi_x_ret'], L=['lt_net', 'lt_chg1', 'lt_chg5'],
             C=['f_dir', 't_dir', 'f_part', 't_part', 'd_part', 'inst_part', 'f_part_rel', 'f_dir5'], B=['size', 'bp', 'ep', 'dy', 'turn20', 'issue250'], D=['lend_vol5', 'lend_fee20', 'lend_fee_chg'],
             E=['rev_yoy', 'rev_sue', 'rev_fresh'], F=['us_gap', 'us_e'], G=['ib750', 'ib1250', 'gb750', 'mseason', 'domseason'], H=['own'], I=['cover'])
LAM = {'gap': 5000., 'e': 50000., 'own': 3.}                      # 收縮強度：只用 2012-2014（own 用 2021）決定，寫死在這裡


def us(cal, cut=None):
    """每個交易日 D 以前最後一個美國收盤，和前一個交易日以前最後一個美國收盤之間的 log 報酬；日期 x 代號"""
    P = {}
    for f in sorted(glob.glob(f'{W.X}/us/*.parquet')):
        d = pd.read_parquet(f, columns=['date', 'adjclose', 'close']); d['date'] = pd.to_datetime(d.date).astype('datetime64[ns]'); d = d if cut is None else d[d.date < cut]; P[os.path.basename(f)[:-8]] = np.log(d.set_index('date').adjclose.astype(float).fillna(d.set_index('date').close))
    P = pd.DataFrame(P).sort_index().ffill(); i = P.index.searchsorted(cal) - 1; q = pd.DataFrame(np.where((i >= 0)[:, None], P.to_numpy()[np.maximum(i, 0)], np.nan), index=cal, columns=P.columns)
    return q.diff()


def roll_ridge(X, Y, lam, win=500, start=250):
    """每天用過去 win 天重估 ridge：Y（日期 x 股票，row D 當天才知道）對 X（row D 盤前就知道），回傳 row D 的預測"""
    x, y = np.nan_to_num(X.to_numpy(float)), np.nan_to_num(Y.to_numpy(float)); n, p = x.shape; out = np.full((n, y.shape[1]), np.nan); s = pd.DataFrame(x).rolling(win, min_periods=60).std().shift(1).to_numpy(); s = np.where((s > 1e-6) & np.isfinite(s), s, np.inf)
    XX, XY = np.zeros((p, p)), np.zeros((p, y.shape[1]))
    for t in range(n):
        if t >= start:
            z = 1 / s[t]
            if lam >= 1e6: out[t] = (x[t] * z) @ (XY * z[:, None]) / lam                  # 收縮到底：只剩每個狀態各自的共變異，等於「和今天相似的日子」的加權平均
            else: A = XX * z[:, None] * z[None, :]; A[np.diag_indices(p)] += lam; out[t] = (x[t] * z) @ np.linalg.solve(A, XY * z[:, None])
        XY += np.outer(x[t], y[t]); XY -= np.outer(x[t - win], y[t - win]) if t >= win else 0
        if lam < 1e6: XX += np.outer(x[t], x[t]); XX -= np.outer(x[t - win], x[t - win]) if t >= win else 0
    return pd.DataFrame(out, index=X.index, columns=Y.columns)


OWN = ['foreign_net', 'trust_net', 'dealer_self_net', 'dealer_hedge_net', 'gap', 'intraday_ret', 'ret1', 'ret5', 'C__sbl_sell_vol', 'C__margin_chg_vol', 'C__daytrade_imb', 'kx_sector_x_beta']


def own(cal, lam=None, cut=None):
    """每支股票自己的斜率和大家的斜率差多少（往 0 收縮，expanding window，每天更新）-> row D 的 x'(b_i - b)"""
    P = pd.read_parquet(ROOT + '/v17/cache/panel17.parquet', columns=['date', 'stock_id', 'resid_r'] + OWN); P['date'] = pd.to_datetime(P.date).astype('datetime64[ns]'); P['stock_id'] = P.stock_id.astype(str)
    if cut is not None: P.loc[P.date >= cut, 'resid_r'] = np.nan; P = P[P.date <= cut]
    d = np.sort(P.date.unique()); piv = lambda c: P.pivot(index='date', columns='stock_id', values=c).reindex(index=d, columns=W.IDS); rk = lambda z: (z.rank(axis=1, pct=True) - .5).fillna(0).to_numpy()      # noqa: E731
    X = np.stack([rk(piv(c)) for c in OWN], 2); Y = rk(piv('resid_r')); n, m, p = X.shape; lam = lam or LAM['own']; out = np.full((n, m), np.nan); A, b = np.zeros((p, p)), np.zeros(p); Ai, bi = np.zeros((m, p, p)), np.zeros((m, p))
    for t in range(n):
        if t >= 120:
            g = np.linalg.solve(A + 10 * np.eye(p), b); r = bi - Ai @ g; out[t] = (X[t] * np.linalg.solve(Ai + lam * np.eye(p), r[:, :, None])[:, :, 0]).sum(1)
        A += X[t].T @ X[t]; b += X[t].T @ Y[t]; Ai += X[t][:, :, None] * X[t][:, None, :]; bi += X[t] * Y[t][:, None]
    return pd.DataFrame(out, index=pd.DatetimeIndex(d), columns=W.IDS).reindex(cal)


def revenue(cal, cut=None):
    z = W._all('rev'); z = z.assign(y=z.revenue_year.astype(int), m=z.revenue_month.astype(int)); F = {k: pd.DataFrame(np.nan, index=cal, columns=W.IDS) for k in ('rev_yoy', 'rev_sue', 'rev_fresh')}
    for s, g in z.groupby('sid'):
        v = g.assign(p=pd.PeriodIndex(year=g.y, month=g.m, freq='M') if False else pd.PeriodIndex.from_fields(year=g.y, month=g.m, freq='M')).drop_duplicates('p', keep='last').set_index('p').revenue.astype(float).sort_index(); v = v[v > 0]; v = v.reindex(pd.period_range(v.index.min(), v.index.max(), freq='M'))
        yoy = np.log(v / v.shift(12)).clip(-1.5, 1.5); q = yoy.shift(1).rolling(12, min_periods=8); sue = ((yoy - q.mean()) / q.std().clip(lower=.03)).clip(-5, 5)
        av = pd.DatetimeIndex([(p + 1).to_timestamp() + pd.Timedelta(days=15 if p.month == 1 else 10) for p in v.index]); i = cal.searchsorted(av)      # 次月 11 日（1 月營收：2 月 16 日）以後的第一個交易日
        for k, y in (('rev_yoy', yoy), ('rev_sue', sue)):
            a = pd.Series(np.nan, index=cal); ok = (i < len(cal)) & y.notna().to_numpy(); a.iloc[i[ok]] = y.to_numpy()[ok]; F[k][s] = a.ffill(limit=45)
        n = pd.Series(np.nan, index=cal); ok = i < len(cal); n.iloc[i[ok]] = i[ok]; age = np.arange(len(cal)) - n.ffill(); F['rev_fresh'][s] = F['rev_sue'][s] * (1 - age / 10).clip(lower=0)
    return F


def build(cut=None, skip=()):
    if cut is not None: cut = pd.Timestamp(cut)
    R = W.load(cut); cal = R['cal']
    if cut is not None:                                                                # 要預測的那一天：只有日期，沒有任何資料
        cal = cal.append(pd.DatetimeIndex([cut])); R = {k: (cal if k == 'cal' else v.reindex(cal)) for k, v in R.items()}
    else: cal = cal.append(pd.DatetimeIndex([cal[-1] + pd.Timedelta(days=1)])); R = {k: (cal if k == 'cal' else v.reindex(cal)) for k, v in R.items()}      # 最後一 row = 下一個交易日
    G, V = {}, R['V']; rk = lambda z: z.rank(axis=1, pct=True) - .5; mean = lambda z, k, m=None: z.rolling(k, min_periods=m or max(3, k // 2)).mean()      # noqa: E731
    if 'q_bid' in R:
        b, a, c, has = R['q_bidv'].fillna(0), R['q_askv'].fillna(0), R['q_close'], R['q_close'].notna() & (R['q_bidv'].fillna(0) + R['q_askv'].fillna(0) > 0); at_b, at_a = c.eq(R['q_bid']).astype(float), c.eq(R['q_ask']).astype(float)
        G['cl_imb'] = ((b - a) / (b + a)).where(has); G['cl_side'] = (at_b - at_a).where(has); G['cl_left'] = ((b * at_b - a * at_a) * 1000 / R['q_vol']).where(has); G['cl_imb5'] = mean(G['cl_imb'], 5)
    if 'ah_bid' in R:
        b, a = R['ah_bid'], R['ah_ask']; G['ah_imb'] = ((b - a) / (b + a)).where(b + a > 0, 0).where(b.notna()); G['ah_left'] = (b - a) * 1000 / V; G['ah_vol'] = R['ah_vol'] * 1000 / V
    basis = (R['fpx'] / R['Cl'] - 1); basis = basis.where(basis.abs() < .1); G['basis'] = basis; G['basis_rel'] = basis - mean(basis, 20); sv = np.log(R['fv'] * 2000 / V + 1e-4).where(R['fv'].notna()); G['ssf_vol'] = sv; G['ssf_vol_rel'] = sv - mean(sv, 20)
    G['oi_chg'] = R['oi'].diff() * 2000 / mean(V, 20); G['oi_x_ret'] = G['oi_chg'] * np.sign(R['cc'])
    if 'lt0_b10' in R: q = (R['lt0_b10'] - R['lt0_s10']) / R['lt0_oi'].where(R['lt0_oi'] > 0); G['lt_net'], G['lt_chg1'], G['lt_chg5'] = q, q.diff(), q.diff(5)
    fb, fs, tb, ts, db, ds, hb, hs = [R[k] for k in ('f_buy', 'f_sell', 't_buy', 't_sell', 'd_buy', 'd_sell', 'h_buy', 'h_sell')]; on = fb.notna() | hb.notna(); di = lambda x, y: ((x - y) / (x + y)).where(x + y > 0, 0).where(on)      # noqa: E731
    G['f_dir'], G['t_dir'] = di(fb, fs), di(tb.fillna(0), ts.fillna(0)); pt = lambda *z: (sum(x.fillna(0) for x in z) / (2 * V)).where(on)      # noqa: E731
    G['f_part'], G['t_part'], G['d_part'], G['inst_part'] = pt(fb, fs), pt(tb, ts), pt(hb, hs), pt(fb, fs, tb, ts, db, ds, hb, hs); G['f_part_rel'] = G['f_part'] / mean(G['f_part'], 20) - 1; G['f_dir5'] = mean(rk(G['f_dir']), 5)
    sh = R['shares'].shift(1); G['size'] = np.log(R['Cl'] * sh); G['bp'] = 1 / R['PBR'].where(R['PBR'] > 0); G['ep'] = (1 / R['PER'].where(R['PER'] > 0)).fillna(0).where(R['PBR'].notna()); G['dy'] = R['dividend_yield']; G['turn20'] = mean(V, 20) / sh; G['issue250'] = np.log(sh / sh.shift(250))
    lv, lf = R['lv'], R['lvf']; w = lambda z, k: z.rolling(k, min_periods=1).sum(); G['lend_vol5'] = w(lv, 5) * 1000 / w(V, 5); fee = lambda k: w(lf, k) / w(lv, k).where(w(lv, k) > 0); G['lend_fee20'] = fee(20).ffill(limit=60); G['lend_fee_chg'] = (fee(5).ffill(limit=20) - fee(60))      # noqa: E731
    e, nt = R['e'], R['nt'].sub(R['nt'].mean(axis=1), axis=0); G['ib750'], G['ib1250'], G['gb750'] = mean(e, 750, 375), mean(e, 1250, 625), mean(nt.clip(-.1, .1), 750, 375)
    F = {k: v.shift(1) for k, v in G.items()}                                           # 收盤後才知道的，全部往後移一個交易日
    ym = cal.year * 12 + cal.month - 1; M = e.groupby(ym).mean(); mm = np.arange(ym.min(), ym.max() + 1); M = M.reindex(mm); past = pd.concat([M.shift(12 * j) for j in range(1, 11)], keys=range(10)); S = past.groupby(level=1).mean().where(past.groupby(level=1).count() >= 3); F['mseason'] = pd.DataFrame(S.loc[ym].to_numpy(), index=cal, columns=e.columns)
    k = pd.Series(ym, index=cal).groupby(ym).cumcount().to_numpy(); E = np.full((len(mm), 25, e.shape[1]), np.nan); ok = k < 25; E[ym[ok] - ym.min(), k[ok]] = e.to_numpy()[ok]; o = np.full(e.shape, np.nan)
    with np.errstate(all='ignore'):
        import warnings; warnings.simplefilter('ignore')
        for t in range(len(cal)):
            j = ym[t] - ym.min(); L = E[max(0, j - 36):j, max(0, k[t] - 1):k[t] + 2]
            if len(L) >= 24: o[t] = np.nanmean(L.reshape(-1, e.shape[1]), 0)
    F['domseason'] = pd.DataFrame(o, index=cal, columns=e.columns); F.update(revenue(cal, cut)); U = us(cal, cut)
    if 'F' not in skip: F['us_gap'] = roll_ridge(U, nt.clip(-.05, .05), LAM['gap']); F['us_e'] = roll_ridge(U, e.clip(-.05, .05), LAM['e'])
    if 'H' not in skip: F['own'] = own(cal, cut=cut)
    if glob.glob(f'{W.X}/susp/*.parquet'):
        z = W._all('susp'); o = pd.DataFrame(0., index=cal, columns=W.IDS); i = cal.searchsorted(z.date.to_numpy())
        for s, t in zip(z.sid, i):
            if 0 < t < len(cal): o.iloc[max(0, t - 5):t, o.columns.get_loc(s)] = 1.
        F['cover'] = o
    return {k: F[k].astype(np.float32) for g in GROUP.values() for k in g if k in F}, R, U


if __name__ == '__main__':
    import time, pickle; t = time.time(); F, R, U = build(); os.makedirs(ROOT + '/v22/cache', exist_ok=True); pickle.dump(F, open(ROOT + '/v22/cache/feat22.pkl', 'wb')); print(f'{time.time() - t:.0f}s, {len(F)} features')
