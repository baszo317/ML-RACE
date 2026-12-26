r"""hist23.py -- 2015-2019 年的 59 個 feature（公開資料，同一套公式；100 檔加額外股票）-> cache\hist59.parquet，M5 的 kernel ridge 用
  python -B hist23.py check    大盤層級的公式在 2020-03 到 2020-12 和 build_features.py 的表比
  python -B hist23.py build"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, json, time; sys.dont_write_bytecode = True; sys.path.insert(0, ROOT + '/v23')
import numpy as np, pandas as pd, wide23 as W, ext_data as X, panel_ext as PE
H, YH = W.H, W.H + '/ext/yh'; IDS = [str(s) for s in json.load(open(W.ROOT + '/data/info.json'))['Top100@Y']]
close = lambda n: (lambda y: pd.Series(pd.to_numeric(y.close, errors='coerce').to_numpy(), pd.to_datetime(y.date)).dropna())(pd.read_csv(f'{YH}/{n}.csv'))      # noqa: E731
before = lambda s, d: pd.Series(np.where((i := np.searchsorted(s.index.values, d.values, 'left') - 1) >= 0, s.to_numpy(float)[np.maximum(i, 0)], np.nan), d)      # noqa: E731


def chips(sid):
    rd = lambda f: (lambda x: x.assign(date=pd.to_datetime(x.date).astype('datetime64[ns]')).drop_duplicates('date', keep='last').set_index('date') if len(x) and 'date' in x.columns else None)(pd.read_parquet(f)) if os.path.exists(f) else None      # noqa: E731
    out = []
    for f, c in ((f'{W.RAW}/TaiwanStockMarginPurchaseShortSale/{sid}.parquet', W.M9), (f'{H}/ext/sbl_h/{sid}.parquet', W.S9), (f'{H}/ext/dayt_h/{sid}.parquet', W.T9)):
        x = rd(f); out.append(pd.DataFrame(columns=c, dtype=float) if x is None else x.reindex(columns=c).apply(pd.to_numeric, errors='coerce'))
    return out


def night(cal):
    """台指期夜盤報酬：夜盤成交量最大的契約，夜盤收盤 / 前一個日盤收盤的 ln；2017-05-16 起"""
    f = H + '/ext/tx_night.parquet'
    if not os.path.exists(f): return pd.Series(np.nan, cal)
    z = pd.read_parquet(f); z['date'] = pd.to_datetime(z.date); z = z[z.contract_date.astype(str).str.fullmatch(r'\d{6}')]; a, b = z[(z.trading_session == 'after_market') & (z.volume > 0)], z[(z.trading_session == 'position') & (z.close > 0)]; a = a.sort_values('volume').groupby('date').tail(1).set_index('date'); p = b.pivot_table(index='date', columns='contract_date', values='close'); out = pd.Series(np.nan, cal)
    for d, r in a.iterrows():
        q = p.index[p.index < d]
        if len(q) and d in out.index and r.contract_date in p.columns: out[d] = np.log(r.close / p.at[q[-1], r.contract_date])
    return out


def tables(ids=None):
    raw = {s: X.build(s).drop(columns='shares_issued') for s in (ids or IDS) if s in set(X.available_ids())}; core = {s: raw[s] for s in IDS if s in raw}
    r = pd.DataFrame({s: pd.Series((x['etl:adj_close'] / x['etl:adj_open'] - 1).to_numpy(), pd.DatetimeIndex(x.date.astype('datetime64[ns]'))) for s, x in core.items()}); r = r[r.index >= '2013-01-02']; cal = r.index[r.notna().sum(axis=1) >= 30]; r = r.loc[cal]; m = r.mean(axis=1); lx, lg = [before(np.log(close(n)).diff(), cal) for n in ('IDX_IXIC', 'IDX_GSPC')]
    a, tw, fx = close('TSM'), close('2330.TW'), close('TWD_X'); on = lambda s, d: s.reindex(s.index.union(d)).ffill().reindex(d).to_numpy(); pr = a * on(fx, a.index) / (5 * on(tw, a.index)) - 1      # noqa: E731
    D = pd.DataFrame({'mkt_r': m, 'mkt_intra_5': m.rolling(5).mean().shift(1), 'us_ixic_ret1': lx, 'us_gspc_ret1_lag1': lg.shift(1), 'C__K_adr_prem_chg_1': before(pr.diff().dropna(), cal), 'night_ret': night(cal)}, cal); return raw, r, D


def etf(dates):
    out = {}
    for e in ('SOXX', 'XLF', 'XLK', 'XLB', 'IYT', 'XLP', 'XLY', 'XLI', 'XLE', 'XLV', 'XLC', 'SPY'): s = close(e); out[e] = before(s / s.shift(1) - 1, dates)
    return pd.DataFrame(out)


def frame(raw, r, D, a, b, ids=None):
    P, _ = W.day_table(); grp = P.groupby('stock_id').group.first().to_dict(); ind = X.industry(); fr = []
    for s in raw:
        grp.setdefault(s, float(PE.group_of(ind.industry_category.get(s, ''))))
        if ids is None or s in ids: F = W.per_stock(raw[s], chips(s), D); F['stock_id'] = s; fr.append(F[(F.date >= a) & (F.date <= b)])
    G = pd.concat(fr, ignore_index=True); G['group'] = G.stock_id.map(grp).astype(float); em = W.etf_map(sorted(set(G.stock_id)), grp); G['C__sector_ret_1'] = etf(pd.DatetimeIndex(sorted(G.date.unique()))).stack().reindex(pd.MultiIndex.from_arrays([G.date, G.stock_id.map(em)])).to_numpy()
    s = r.T.groupby(lambda q: grp[q]).mean().T.shift(1).stack(); G['sector_intra_prev'] = s.reindex(pd.MultiIndex.from_arrays([G.date, G.group])).to_numpy(); return W.finish(G, D)


def check():
    raw, r, D = tables(IDS); _, L = W.day_table(); w = L.index[(L.index >= '2020-03-02') & (L.index <= '2020-12-31')]
    for k in D.columns: x, y = L.loc[w, k], D[k].reindex(w); ok = x.notna() & y.notna(); print(k, 'corr', round(float(np.corrcoef(x[ok], y[ok])[0, 1]), 4) if ok.sum() > 9 else 'no data', 'mean abs difference', f'{float((x - y).abs().mean()):.2e}')
    P, _ = W.day_table(); G = frame(raw, r, D, '2020-03-02', '2020-12-31', IDS[:12]); b = P[['date', 'stock_id'] + W.F59].merge(G, on=['date', 'stock_id'], suffixes=('', '_h')); o = []
    for f in W.F59:
        if f in W.XR: continue
        x, y = b[f].to_numpy(float), b[f + '_h'].to_numpy(float); ok = ~np.isnan(x) & ~np.isnan(y); o.append((f, round(float(np.corrcoef(x[ok], y[ok])[0, 1]), 4) if ok.sum() > 50 else None))
    print(len(b), 'rows; correlation with the live table', o)


def build():
    t0 = time.time(); ext = pd.read_csv(H + '/ext_ids.csv', dtype=str).stock_id.tolist(); raw, r, D = tables(IDS + ext); U = PE.universe(300, range(2015, 2020)); print(f'{len(raw)} stocks, {len(D)} days, {time.time() - t0:.0f}s', {y: len(v & set(raw)) for y, v in U.items()}, flush=True)
    G = frame(raw, r, D, '2015-01-05', '2019-12-31'); print(f'features {time.time() - t0:.0f}s', flush=True); core = G[G.stock_id.isin(IDS)]; G = W.ranks(G.copy(), core); G['inu'] = [s in U[y] for s, y in zip(G.stock_id, G.date.dt.year)]; G['resid_r'] = G.target_r - D.mkt_r.reindex(G.date).to_numpy(); G['y_resid'] = (G.resid_r > 0).astype(float).where(G.resid_r.notna()); nm = sys.argv[2] if len(sys.argv) > 2 else 'hist59'
    G[['date', 'stock_id', 'inu', 'target_r', 'resid_r', 'y_resid'] + W.F59].astype({f: 'float32' for f in W.F59}).to_parquet(H + f'/cache/{nm}_all.parquet', index=False); G = G[G.inu & G.resid_r.notna()].reset_index(drop=True)
    G[['date', 'stock_id', 'target_r', 'resid_r', 'y_resid'] + W.F59].astype({f: 'float32' for f in W.F59}).to_parquet(H + f'/cache/{nm}.parquet', index=False)
    print(f'{len(G)} rows, {G.stock_id.nunique()} stocks, {G.date.nunique()} days, {G.date.min().date()}..{G.date.max().date()}, {time.time() - t0:.0f}s')


if __name__ == '__main__': {'check': check, 'build': build}[sys.argv[1]]()
