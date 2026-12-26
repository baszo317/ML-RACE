r"""raw22.py -- 把 ext\ 的新資料整理成「日期 x 股票」的表（當天收盤後的值，還沒有 shift）。load(cut) 只留日期 < cut 的資料，給截斷測試用"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import glob, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(HERE, 'ext')
IDS = [str(s) for s in json.load(open(ROOT + '/data/info.json', encoding='utf-8'))['Top100@Y']]
_mem = {}


def _all(g, cols=None):
    if g not in _mem:
        L = []
        for f in sorted(glob.glob(f'{X}/{g}/*.parquet')):
            d = pd.read_parquet(f)
            if len(d): d['sid'] = os.path.basename(f)[:-8]; L.append(d)
        z = pd.concat(L, ignore_index=True); z['date'] = pd.to_datetime(z.date).astype('datetime64[ns]'); _mem[g] = z
    return _mem[g]


def _exch(k):
    if k not in _mem:
        z = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{X}/exch/{k}/*.parquet'))], ignore_index=True); z['date'] = pd.to_datetime(z.date).astype('datetime64[ns]'); _mem[k] = z[z.stock_id.isin(IDS)]
    return _mem[k]


def load(cut=None, need=('price', 'inst', 'per', 'hold', 'ssf', 'lt', 'mi', 'bft', 'lend')):
    """回傳 dict：名稱 -> 日期 x 股票（IDS 的順序）；'cal' = 交易日；cut 給了就只留日期 < cut 的 row"""
    c = lambda z: z if cut is None else z[z.date < cut]      # noqa: E731
    p = c(_all('price')); cal = pd.DatetimeIndex(np.sort(p.date.unique())); R = {'cal': cal}
    piv = lambda z, v: z.pivot_table(index='date', columns='sid' if 'sid' in z else 'stock_id', values=v, aggfunc='last').reindex(index=cal, columns=IDS)      # noqa: E731
    p = p[(p.open > 0) & (p.close > 0)]
    for v, n in (('open', 'O'), ('close', 'Cl'), ('max', 'H'), ('min', 'Lo'), ('Trading_Volume', 'V'), ('Trading_money', 'M'), ('Trading_turnover', 'N')): R[n] = piv(p, v).astype(float)
    a = pd.read_parquet(ROOT + '/data/ref/corporate_actions.parquet'); a['date'] = pd.to_datetime(a.date).astype('datetime64[ns]'); a = a[a.stock_id.astype(str).isin(IDS) & (a.ref_price > 0)]; a = a if cut is None else a[a.date < cut]
    ref = a.assign(sid=a.stock_id.astype(str)).pivot_table(index='date', columns='sid', values='ref_price', aggfunc='last').reindex(index=cal, columns=IDS)
    R['pc'] = R['Cl'].shift(1).where(ref.isna(), ref); R['r'] = R['Cl'] / R['O'] - 1; R['nt'] = R['O'] / R['pc'] - 1; R['cc'] = R['Cl'] / R['pc'] - 1; R['e'] = R['r'].sub(R['r'].mean(axis=1), axis=0)
    if 'inst' in need:
        z = c(_all('inst')); z = z[z.name.isin(['Foreign_Investor', 'Investment_Trust', 'Dealer_self', 'Dealer_Hedging', 'Dealer'])]
        for n, k in (('Foreign_Investor', 'f'), ('Investment_Trust', 't'), ('Dealer_self', 'd'), ('Dealer_Hedging', 'h')):
            for s in ('buy', 'sell'): R[f'{k}_{s}'] = piv(z[z.name == n], s).astype(float)
    if 'per' in need:
        z = c(_all('per'))
        for v in ('PER', 'PBR', 'dividend_yield'): R[v] = piv(z, v).astype(float)
    if 'hold' in need: R['shares'] = piv(c(_all('hold')), 'NumberOfSharesIssued').astype(float).replace(0, np.nan).ffill()
    if 'ssf' in need:
        z = c(_all('ssf')); z = z[(z.trading_session == 'position') & z.contract_date.astype(str).str.fullmatch(r'\d{6}')]
        g = z.groupby(['date', 'sid']); T = g[['volume', 'open_interest']].sum().reset_index(); R['fv'], R['oi'] = piv(T, 'volume').astype(float), piv(T, 'open_interest').astype(float)
        q = z[(z.volume > 0)].sort_values(['date', 'sid', 'volume']); q = q.groupby(['date', 'sid']).tail(1); q['px'] = q.settlement_price.where(q.settlement_price > 0, q.close); R['fpx'], R['fcl'], R['fop'] = piv(q, 'px').astype(float), piv(q, 'close').astype(float), piv(q, 'open').astype(float)
    if 'lt' in need and glob.glob(f'{X}/exch/lt/*.parquet'):
        if 'lt' not in _mem:
            z = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{X}/exch/lt/*.parquet'))], ignore_index=True); z.columns = ['date', 'code', 'name', 'month', 'kind', 'b5', 's5', 'b10', 's10', 'oi'][:z.shape[1]]
            m = pd.read_csv(f'{X}/ssf_map.csv', dtype=str); m = m[m.code.str.endswith('F')].drop_duplicates('stock_id'); z = z[(z.month == '999999')]; z['sid'] = z.code.str.strip().map(dict(zip(m.code.str[:2], m.stock_id)))
            z = z[z.sid.notna()].copy(); z['date'] = pd.to_datetime(z.date).astype('datetime64[ns]')
            for v in ('b5', 's5', 'b10', 's10', 'oi'): z[v] = pd.to_numeric(z[v].str.replace(',', ''), errors='coerce')
            _mem['lt'] = z.drop_duplicates(['date', 'sid', 'kind'], keep='last')
        z = c(_mem['lt'])
        for k in ('0', '1'):
            y = z[z.kind == k]
            for v in ('b5', 's5', 'b10', 's10', 'oi'): R[f'lt{k}_{v}'] = piv(y, v).astype(float)
    if 'mi' in need and glob.glob(f'{X}/exch/mi/*.parquet'):
        z = pd.concat([_exch('mi')] + ([_exch('otc')] if glob.glob(f'{X}/exch/otc/*.parquet') else [])); z = c(z)
        for v in ('bid', 'bidv', 'ask', 'askv', 'close', 'vol'): R[f'q_{v}'] = piv(z, v).astype(float)
    if 'bft' in need and glob.glob(f'{X}/exch/bft/*.parquet'):
        z = c(_exch('bft'))
        for v in ('ah_vol', 'ah_bid', 'ah_ask'): R[v] = piv(z, v).astype(float)
    if 'lend' in need:
        z = c(_all('lend')); z = z.assign(vf=z.volume.astype(float) * z.fee_rate.astype(float), v=z.volume.astype(float)); T = z.groupby(['date', 'sid'])[['v', 'vf']].sum().reset_index(); on = pd.DataFrame({s: 1. for s in z.sid.unique()}, index=cal).reindex(columns=IDS)
        R['lv'] = piv(T, 'v').astype(float).fillna(0) * on; R['lvf'] = piv(T, 'vf').astype(float).fillna(0) * on
    return R
