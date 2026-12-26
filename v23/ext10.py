r"""ext10.py -- 額外股票的 10 個新 feature（sets.json 的 s8k，公式同 v22 的 feat22 / feat22c），M5 的 kernel ridge 用
  python -B ext10.py check   Top100 用同一段程式重算，和 v22 的表比
  python -B ext10.py new     -> cache\ext10.pkl（名稱 -> 日期 x 股票）；個股期貨的 basis、basis_rel 沒有資料，留缺值"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, glob, json, pickle, time; sys.dont_write_bytecode = True; sys.path[:0] = [ROOT + '/v23', ROOT + '/v22']
import numpy as np, pandas as pd, raw22 as W
H, RAW = ROOT + '/v23', ROOT + '/data/extra/finmind'; NEW = json.load(open(ROOT + '/v22/sets.json', encoding='utf-8'))['s8k']
FIVE = ['Foreign_Investor', 'Investment_Trust', 'Dealer_self', 'Dealer_Hedging', 'Dealer']


def tables(ids, cal, core):
    """每支股票的原始表 -> 日期 x 股票"""
    T = {k: {} for k in ('O', 'Cl', 'V', 'part', 'PER', 'PBR', 'dy')}
    for s in ids:
        f = (lambda g, ds: f'{W.X}/{g}/{s}.parquet' if core else f'{RAW}/{ds}/{s}.parquet'); rd = lambda q: (lambda z: z.assign(date=pd.to_datetime(z.date).astype('datetime64[ns]')))(pd.read_parquet(q)) if os.path.exists(q) else None      # noqa: E731
        p = rd(f('price', 'TaiwanStockPrice')); p = p[(p.open > 0) & (p.close > 0)].drop_duplicates('date', keep='last').set_index('date'); T['O'][s], T['Cl'][s], T['V'][s] = p.open.astype(float), p.close.astype(float), p.Trading_Volume.astype(float)
        z = rd(f('inst', 'TaiwanStockInstitutionalInvestorsBuySell'))
        if z is not None and len(z): z = z[z.name.isin(FIVE[:4])]; T['part'][s] = z.assign(q=z.buy.astype(float) + z.sell.astype(float)).groupby('date').q.sum(); on = z[z.name.isin([FIVE[0], FIVE[3]])].date.unique(); T['part'][s] = T['part'][s][T['part'][s].index.isin(on)]
        z = rd(f('per', 'TaiwanStockPER'))
        if z is not None and len(z): z = z.drop_duplicates('date', keep='last').set_index('date'); T['PER'][s], T['PBR'][s], T['dy'][s] = z.PER.astype(float), z.PBR.astype(float), z.dividend_yield.astype(float)
    return {k: pd.DataFrame(v).reindex(index=cal, columns=ids) for k, v in T.items()}


def closing(ids, cal):
    z = pd.concat([pd.read_parquet(f) for k in ('mi', 'otc') for f in sorted(glob.glob(f'{W.X}/exch/{k}/*.parquet'))], ignore_index=True); z = z[z.stock_id.isin(ids)]; z['date'] = pd.to_datetime(z.date).astype('datetime64[ns]'); return {v: z.pivot_table(index='date', columns='stock_id', values=v, aggfunc='last').reindex(index=cal, columns=ids).astype(float) for v in ('bid', 'bidv', 'ask', 'askv', 'close', 'vol')}


def feats(ids, core=False):
    from v22sim import standard, predict, blocks
    import feat22c as F3
    R = W.load(need=('inst', 'ssf')); cal = R['cal']; T = tables(ids, cal, core); m = R['r'].mean(axis=1); e = (T['Cl'] / T['O'] - 1).sub(m, axis=0); G = {}
    G['inst_part'] = T['part'] / (2 * T['V']); G['ep'] = (1 / T['PER'].where(T['PER'] > 0)).fillna(0).where(T['PBR'].notna()); G['dy'] = T['dy']; q = closing(ids, cal); bv, av = q['bidv'].fillna(0), q['askv'].fillna(0); has = q['close'].notna() & (bv + av > 0); at_b, at_a = q['close'].eq(q['bid']).astype(float), q['close'].eq(q['ask']).astype(float)
    G['cl_side'], G['cl_left'] = (at_b - at_a).where(has), ((bv * at_b - av * at_a) * 1000 / q['vol']).where(has); cal2 = cal.append(pd.DatetimeIndex([cal[-1] + pd.Timedelta(days=1)])); G = {k: v.reindex(cal2).shift(1) for k, v in G.items()}
    R = {k: (cal2 if k == 'cal' else v.reindex(cal2)) for k, v in R.items()}; B, _ = blocks(R); Z = {k: standard(v) for k, v in B.items()}; Y = e.reindex(cal2).clip(-.05, .05)
    for n, L in F3.SET.items(): G[n] = predict([Z[k] for k in L], Y, 1000)
    return {k: v.astype(np.float32) for k, v in G.items()}


def check():
    G = feats(W.IDS, core=True); A = {}
    for q in ('feat22', 'feat22c'): A.update(pickle.load(open(f'{W.HERE}/cache/{q}.pkl', 'rb')))
    for k, v in G.items():
        a, b = A[k].loc['2020-03-02':'2026-07-31'].to_numpy(float), v.loc['2020-03-02':'2026-07-31'].to_numpy(float); ok = ~np.isnan(a) & ~np.isnan(b); print(f'{k:10s} corr {np.corrcoef(a[ok], b[ok])[0, 1]:.5f}  same {np.isclose(a[ok], b[ok], rtol=1e-3, atol=1e-6).mean():.4f}  missing {np.isnan(a).mean():.4f} / {np.isnan(b).mean():.4f}')


def new():
    t = time.time(); os.makedirs(H + '/cache', exist_ok=True); ids = pd.read_csv(H + '/ext_ids.csv', dtype=str).stock_id.tolist(); G = feats(ids); z = G['ep']; [G.setdefault(k, pd.DataFrame(np.nan, z.index, z.columns, np.float32)) for k in NEW]; pickle.dump({k: G[k] for k in NEW}, open(H + '/cache/ext10.pkl', 'wb')); print(f'{time.time() - t:.0f}s', {k: round(float(G[k].loc['2020-03-02':'2026-07-31'].notna().mean().mean()), 3) for k in NEW})


if __name__ == '__main__': {'check': check, 'new': new}[sys.argv[1]]()
