r"""wide23.py -- 用同一套公式替任何一支股票算 sel_59 的 59 個 feature；M5 的 kernel ridge 用它算額外 287 檔股票（2020 年起）。
  python -B wide23.py check          Top100 用這支程式重算，和 build_features.py 的表比
  python -B wide23.py build          額外股票（每年只用前一年年底市值前 300 名）-> cache\ext59.parquet
公式來源：transformer\comp_features._stock、v5\features_extra、v9\features_v3、rolling9.add_sigma、v10\alpha158、v17\step6、step8、build_panel.feat_C / feat_K。
名次類（xr_、rank_）：額外股票的值放進當天 Top100 裡的位置，Top100 自己的名次不變。"""
import os, sys, json, time; sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT + '/v10', ROOT + '/v7', ROOT + '/transformer']
import numpy as np, pandas as pd
RAW, RS = ROOT + '/data/extra/finmind', ROOT + '/race ver/race_std/ext'; H = ROOT + '/v23'
F59 = json.load(open(ROOT + '/v17/results/ext/selected_features.json', encoding='utf-8'))['features']
XR = [f for f in F59 if f.startswith('xr_')] + ['C__rank_sbl_sell_vol']
M9 = ['MarginPurchaseTodayBalance', 'MarginPurchaseYesterdayBalance', 'MarginPurchaseLimit', 'ShortSaleTodayBalance', 'ShortSaleYesterdayBalance']
S9 = ['SBLShortSalesShortSales', 'SBLShortSalesCurrentDayBalance', 'SBLShortSalesPreviousDayBalance']; T9 = ['Volume', 'BuyAmount', 'SellAmount']


def chips(sid, core):
    """融資融券、借券、當沖：日期 index 的表"""
    def rd(ds, new):
        f = f'{RS}/finmind/{ds}/{sid}.csv' if core else (f'{RAW}/{ds}/{sid}.parquet' if new is None else f'{H}/ext/{new}/{sid}.parquet')
        if not os.path.exists(f): return None
        x = pd.read_csv(f) if core else pd.read_parquet(f)
        if not len(x) or 'date' not in x.columns: return None
        x['date'] = pd.to_datetime(x.date).astype('datetime64[ns]'); return x.drop_duplicates('date', keep='last').set_index('date')
    out = []
    for ds, new, cols in (('TaiwanStockMarginPurchaseShortSale', None, M9), ('TaiwanDailyShortSaleBalances', 'sbl', S9), ('TaiwanStockDayTrading', 'dayt', T9)):
        x = rd(ds, new); out.append(pd.DataFrame(columns=cols, dtype=float) if x is None else x.reindex(columns=cols).apply(pd.to_numeric, errors='coerce'))
    return out


def resi(c, d):
    """alpha158 的 RESI：最近 d 天對時間做 OLS，最後一天的殘差 / 收盤價"""
    import alpha158 as A
    return A._regression(c, d)[2] / c


def per_stock(df, mk, day):
    """df：競賽格式的一支股票；mk：chips()；day：日期 index 的大盤資料（us_ixic_ret1、mkt_r）。回傳 row D = D 開盤前知道的值"""
    df = df.sort_values('date').reset_index(drop=True); d = pd.DatetimeIndex(df.date.astype('datetime64[ns]')); o, h, l, c = [df[f'etl:adj_{k}'].astype(float) for k in ('open', 'high', 'low', 'close')]; v = df['price:成交股數'].astype(float); cols = df.columns
    fn, tn, ds = [df[cols[i]].astype(float) for i in (9, 10, 11)]; adv = v.rolling(20).mean(); r, gl, gs, cc, r1 = (c - o) / o, np.log(o / c.shift()), o / c.shift() - 1, c / c.shift() - 1, np.log(c).diff(); vol = v.where(v > 0); m = lambda x, k, mp: x.rolling(k, min_periods=mp).mean()      # noqa: E731
    e = r - day.mkt_r.reindex(d).to_numpy(); F = {}
    F['trust_net'], F['foreign_net'], F['dself'] = tn / adv, fn / adv, ds / adv; F['trust_net_5d'], F['foreign_net_5d'] = tn.rolling(5).sum() / adv / 5, fn.rolling(5).sum() / adv / 5
    F['gap'], F['range'], F['ret1'], F['intraday_ret'] = gl, (h - l) / c, r1, np.log(c / o)
    for k, q in ((20, 10), (60, 30), (250, 120)): F[f'ib{k}'], F[f'gb{k}'] = m(r, k, q), m(gl, k, q)
    F['absr_60'] = r.abs().clip(upper=.05).rolling(60, min_periods=20).mean(); F['rv'] = e.rolling(60, min_periods=30).std()
    F['C__gap_mean_5'] = m(gs, 5, 2); F['C__dself_net'] = ds / vol; F['C__dself_net_20'] = ds.rolling(20, min_periods=10).sum() / vol.rolling(20, min_periods=10).sum(); F['C__std_5'] = cc.rolling(5, min_periods=3).std()
    s20 = r.rolling(20, min_periods=10).std(); F['C__intra_sharpe_20'] = m(r, 20, 10) / s20.where(s20 > 0)
    cv = c.to_numpy(float); lv = np.log(v / v.shift(1) + 1); cr = c / c.shift(1); R = lambda x, k: x.rolling(k, min_periods=1)      # noqa: E731
    F['a158_QTLD5'], F['a158_MIN5'], F['a158_MAX10'], F['a158_STD30'] = R(c, 5).quantile(.2) / c, R(l, 5).min() / c, R(h, 10).max() / c, R(c, 30).std() / c
    for k in (10, 20, 30): F[f'a158_RESI{k}'] = pd.Series(resi(cv, k))
    q = R(cr, 10).corr(lv); q[np.isclose(R(cr, 10).std(), 0, atol=2e-5) | np.isclose(R(lv, 10).std(), 0, atol=2e-5)] = np.nan; F['a158_CORD10'] = q
    M, S, T = [x.reindex(d).reset_index(drop=True) for x in mk]; v5 = vol.rolling(5, min_periods=3).sum(); mb, sb, bal = M[M9[0]], M[M9[3]], S[S9[1]]
    F['C__margin_chg_vol'] = (mb - M[M9[1]]) * 1000 / vol; F['C__margin_util'] = mb / M[M9[2]].where(M[M9[2]] > 0); F['mc5'] = (mb - mb.shift(5)) * 1000 / v5; F['short_chg_vol'] = (sb - M[M9[4]]) * 1000 / vol; F['C__short_chg5'] = (sb - sb.shift(5)) * 1000 / v5
    F['sbl_sell_vol'] = S[S9[0]] / vol; F['C__sbl_chg_vol'] = (bal - S[S9[2]]) / vol; dr = T['Volume'] / vol; F['dt_rel'] = dr / dr.rolling(20, min_periods=10).mean(); F['C__daytrade_imb'] = (T.BuyAmount - T.SellAmount) / (T.BuyAmount + T.SellAmount).where((T.BuyAmount + T.SellAmount) > 0)
    F = pd.DataFrame(F).replace([np.inf, -np.inf], np.nan).shift(1)
    F['dow_bias_e'] = e.groupby(d.dayofweek).transform(lambda s: s.shift(1).rolling(52, min_periods=20).mean()); us = pd.Series(day.us_ixic_ret1.reindex(d).to_numpy()); F['beta'] = (gl.rolling(120, min_periods=60).cov(us) / us.rolling(120, min_periods=60).var()).shift(1)
    F['target_r'] = r; F.insert(0, 'date', d); return F


def finish(F, day):
    """加上大盤、產業、交乘項（名次最後再算）。F 要有 date、stock_id、group、etf"""
    i = lambda k: day[k].reindex(F.date).to_numpy(); G = F.copy(); adr, night = i('C__K_adr_prem_chg_1'), i('night_ret')      # noqa: E731
    G['C__K_adr_prem_chg_1'], G['us_gspc_ret1_lag1'], G['mkt_intra_5'] = adr, i('us_gspc_ret1_lag1'), i('mkt_intra_5'); G['is_fin'] = (G.group == 0).astype(float)
    dv = lambda a, b: a / b.where(b.abs() > 1e-6)      # noqa: E731
    X = dict(cx_gb60_d_absr=dv(G.gb60, G.absr_60), cx_ib250_m_gb250=G.ib250 - G.gb250, cx_ib60_m_gb60=G.ib60 - G.gb60, cx_ib20_m_gb20=G.ib20 - G.gb20, cx_rv_x_night=G.rv * night, cx_trust_m_foreign=G.trust_net - G.foreign_net, cx_ib250_d_absr=dv(G.ib250, G.absr_60), cx_ib60_d_absr=dv(G.ib60, G.absr_60), cx_gb20_m_gb60=G.gb20 - G.gb60, cx_foreign_acc=G.foreign_net - G.foreign_net_5d,
             kx_adr_prem_chg_x_beta=adr * G.beta, kx_sector_x_beta=G.C__sector_ret_1 * G.beta, kx_dt_rel_x_ret1=G.dt_rel * G.ret1, kx_dt_imb_x_intra=G.C__daytrade_imb * G.intraday_ret, kx_sbl_sell_p_short=G.sbl_sell_vol + G.short_chg_vol, kx_short_all_chg=G.short_chg_vol + G.C__sbl_chg_vol, kx_inst_m_margin=G.foreign_net + G.trust_net + G.dself - G.C__margin_chg_vol, kx_margin_m_short=G.C__margin_chg_vol - G.short_chg_vol)
    for k, z in X.items(): G[k] = z.replace([np.inf, -np.inf], np.nan)
    G['dealer_self_net'], G['intra_bias_60'], G['rank_sbl_sell_vol'] = G.dself, G.ib60, G.sbl_sell_vol; return G


def ranks(G, core):
    """名次：放進當天 core（Top100）裡的位置，-0.5 到 0.5"""
    for f in XR:
        b = f[3:] if f.startswith('xr_') else 'rank_sbl_sell_vol'; old = f.startswith('xr_'); out = np.full(len(G), np.nan, np.float32); x = G[b].to_numpy(np.float32); c = core[b].to_numpy(np.float32); ci = core.groupby('date').indices; gi = G.groupby('date').indices
        for d, w in gi.items():
            if d not in ci: continue
            z = np.sort(c[ci[d]]); z = z[~np.isnan(z)]; n = len(z); a = x[w]; ok = ~np.isnan(a)
            if n < 2: continue
            lo, hi = np.searchsorted(z, a[ok], 'left'), np.searchsorted(z, a[ok], 'right'); eq = hi - lo; k = np.where(eq > 0, lo + (eq + 1) / 2, lo + .5); q = np.full(len(a), np.nan); q[ok] = np.clip(k / n, 0, 1) - .5 if old else np.clip((k - 1) / (n - 1), 0, 1) - .5; out[w] = q
        G[f] = out
    return G


def day_table():
    P = pd.read_parquet(ROOT + '/v17/cache/panel17.parquet'); P['date'] = pd.to_datetime(P.date).astype('datetime64[ns]'); P['stock_id'] = P.stock_id.astype(str); D = P.groupby('date')[['night_ret', 'C__K_adr_prem_chg_1', 'us_gspc_ret1_lag1', 'mkt_intra_5', 'us_ixic_ret1', 'mkt_r']].first(); return P, D


def longer(D):
    """per-stock 的滾動視窗需要 2020-03 以前的大盤平均和 Nasdaq：用競賽資料補（2018 起）"""
    import comp_features as CF
    g = CF.read_global(ROOT + '/data/global/global_data.csv'); us = pd.Series(np.log(g['^IXIC']).diff().to_numpy(), g.date.astype('datetime64[ns]')); ids = json.load(open(ROOT + '/data/info.json'))['Top100@Y']; r = {}
    raw = {s: CF.read_market(f'{ROOT}/data/market/{s}.csv') for s in ids}
    for s, x in raw.items(): r[s] = pd.Series((x['etl:adj_close'] / x['etl:adj_open'] - 1).to_numpy(), x.date.astype('datetime64[ns]'))
    m = pd.DataFrame(r).mean(axis=1); i = m.index.union(D.index); D = D.reindex(i); D['mkt_r'] = m.reindex(i); D['us_ixic_ret1'] = us.reindex(us.index.union(i)).ffill().reindex(i)
    if os.environ.get('USFIX'):      # USFIX=1：競賽的 global 檔在美國或韓國休市那天沒有資料，美股會對到前一天；改用 Yahoo「D 以前最後一個美股交易日的報酬」（M5 沒有用）
        def last(n): y = pd.read_csv(f'{H}/ext/yh/{n}.csv'); s = np.log(pd.Series(pd.to_numeric(y.close, errors='coerce').to_numpy(), pd.to_datetime(y.date)).dropna()).diff().dropna(); return pd.Series(s.to_numpy()[np.searchsorted(s.index.values, D.index.values, 'left') - 1], D.index)
        D['us_ixic_ret1'], D['us_gspc_ret1_lag1'] = last('IDX_IXIC'), last('IDX_GSPC').shift(1)
    return D, raw


def etf_map(ids, grp):
    src = open(ROOT + '/race ver/race_std/research/build_panel.py', encoding='utf-8').read(); ns = {}; exec(src[src.index('ETF_RULES = ['):src.index('K_STOCK = [')], ns); I = pd.read_csv(RS + '/finmind/TaiwanStockInfo.csv', dtype={'stock_id': str}); c = {s: [str(x) for x in g.industry_category.unique() if 'ETF' not in str(x)] for s, g in I.groupby('stock_id')}
    return {s: ns['CARRIERS'].get(s) or next((e for ks, e in ns['ETF_RULES'] if any(k in x for x in c.get(s, []) for k in ks)), None) or {0: 'XLF', 1: 'SOXX', 2: 'XLK'}.get(grp.get(s), 'SPY') for s in ids}


def etf_ret(dates):
    """每個產業 ETF 在 D 以前最後一個美股交易日的報酬"""
    out = {}
    for e in ('SOXX', 'XLF', 'XLK', 'XLB', 'IYT', 'XLP', 'XLY', 'XLI', 'XLE', 'XLV', 'XLC', 'SPY'):
        y = pd.read_csv(f'{RS}/yahoo/{e}.csv'); s = pd.Series(pd.to_numeric(y.close, errors='coerce').to_numpy(), pd.to_datetime(y.date)).dropna(); s = (s / s.shift(1) - 1); i = np.searchsorted(s.index.values, dates.values, 'left') - 1; out[e] = pd.Series(np.where(i >= 0, s.to_numpy()[np.maximum(i, 0)], np.nan), dates)
    return pd.DataFrame(out)


def assemble(frames, grp, D, P):
    G = pd.concat(frames, ignore_index=True); G['group'] = G.stock_id.map(grp).astype(float); em = etf_map(sorted(set(G.stock_id)), grp); E = etf_ret(pd.DatetimeIndex(sorted(G.date.unique()))); e = G.stock_id.map(em); G['C__sector_ret_1'] = E.stack().reindex(pd.MultiIndex.from_arrays([G.date, e])).to_numpy()
    s = P.groupby(['group', 'date']).sector_intra_prev.first(); G['sector_intra_prev'] = s.reindex(pd.MultiIndex.from_arrays([G.group, G.date])).to_numpy(); return finish(G, D)


def core_frame(ids=None):
    P, D0 = day_table(); D, raw = longer(D0); grp = P.groupby('stock_id').group.first().to_dict(); fr = []
    for s in (ids or raw): F = per_stock(raw[s], chips(s, True), D); F['stock_id'] = s; fr.append(F[F.date >= '2020-03-02'])
    return assemble(fr, grp, D, P), P, D


def check():
    t0 = time.time(); G, P, D = core_frame(); G = ranks(G, G); print(f'{len(G)} rows, {time.time() - t0:.0f}s'); a = P[(P.date >= '2020-03-02') & (P.date <= '2026-11-09')].sort_values(['date', 'stock_id']).reset_index(drop=True); b = a[['date', 'stock_id']].merge(G, on=['date', 'stock_id'], how='left'); print('rows', len(a), 'found', float(b.target_r.notna().mean())); out = []
    for f in F59:
        x, y = a[f].to_numpy(float), b[f].to_numpy(float); ok = ~np.isnan(x) & ~np.isnan(y); out.append((f, np.corrcoef(x[ok], y[ok])[0, 1], float(np.isclose(x[ok], y[ok], rtol=1e-3, atol=1e-6).mean()), float(np.isnan(x).mean()), float(np.isnan(y).mean())))
    T = pd.DataFrame(out, columns=['feature', 'corr', 'same', 'nan_live', 'nan_here']); print(T.round(4).to_string()); T.to_csv(H + '/results/check59.csv', index=False); print('below .99:', T[T['corr'] < .99].feature.tolist())


def in_universe(G, U):
    """那一年在名單裡（U：年 -> 前一年年底市值前 300 名）"""
    return np.array([s in U[y] for s, y in zip(G.stock_id, G.date.dt.year)], bool)


def build():
    import ext_data as X, panel_ext as PE
    t0 = time.time(); core, P, D = core_frame(); D0 = day_table()[1]; U = PE.universe(300, range(2020, 2027)); ind = X.industry(); ids = pd.read_csv(H + '/ext_ids.csv', dtype=str).stock_id.tolist(); grp = {s: float(PE.group_of(ind.industry_category.get(s, ''))) for s in ids}; fr = []
    for s in ids: F = per_stock(X.build(s).drop(columns='shares_issued'), chips(s, False), D); F['stock_id'] = s; fr.append(F[F.date >= '2020-03-02'])
    G = assemble(fr, grp, D, P); G = G[in_universe(G, U) & G.date.isin(D0.index)].reset_index(drop=True); G = ranks(G, core); G['resid_r'] = G.target_r - D.mkt_r.reindex(G.date).to_numpy(); G['y_resid'] = (G.resid_r > 0).astype(float).where(G.resid_r.notna()); G = G[G.resid_r.notna()].reset_index(drop=True)
    G[['date', 'stock_id', 'target_r', 'resid_r', 'y_resid'] + F59].astype({f: 'float32' for f in F59}).to_parquet(H + '/cache/ext59.parquet', index=False); print(f'{len(G)} rows, {G.stock_id.nunique()} stocks, {G.date.min().date()}..{G.date.max().date()}, {time.time() - t0:.0f}s')


if __name__ == '__main__': os.makedirs(H + '/cache', exist_ok=True); os.makedirs(H + '/results', exist_ok=True); {'check': check, 'build': build}[sys.argv[1]]()
