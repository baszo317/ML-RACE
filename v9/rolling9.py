r"""
rolling9.py -- base feature table: v5\ens_lib.build_panel + the 5 features of features_v3 (and their ranks) + the TX futures
night session (2) + the size of recent daily moves (2); trading calendar and ex-dividend helpers.
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for _p in (os.path.join(ROOT, 'v5'), os.path.join(ROOT, 'transformer'), HERE):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)
import ens_lib as E

DATA = E.DATA
NIGHT = ['night_ret', 'night_range']
SIG = ['absr_60', 'absres_60']
TX_CSV = os.path.join(ROOT, 'v7', 'data', 'tx_daily.csv')

# ------------------------------------------------------------------ panels
def closed_days(data_dir=DATA):
    """days the market did not open although the calendar published in advance has them (2026-10-23 typhoon day): hand-made
    data\\ref\\closures_manual.csv, columns date,reason"""
    f = os.path.join(data_dir, 'ref', 'closures_manual.csv')
    if not os.path.exists(f):
        return pd.DatetimeIndex([], dtype='datetime64[ns]')
    c = pd.read_csv(f, dtype=str, encoding='utf-8-sig', encoding_errors='replace')['date'].dropna().str.strip()
    return pd.DatetimeIndex(pd.to_datetime(c[c != ''].tolist())).astype('datetime64[ns]')

def next_trading_day(d, data_dir=DATA):
    """first trading day after d: data\\ref\\calendar.parquet without the closed days (Mon-Fri if the calendar is unreadable)"""
    closed = set(closed_days(data_dir).strftime('%Y-%m-%d')); d = pd.Timestamp(d)
    try:
        cal = pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(os.path.join(data_dir, 'ref', 'calendar.parquet')).date)).sort_values()
        later = [x for x in cal[cal > d] if x.strftime('%Y-%m-%d') not in closed]
        if later:
            return pd.Timestamp(later[0])
    except Exception:
        pass
    x = d + pd.offsets.BDay(1)
    while x.strftime('%Y-%m-%d') in closed:
        x = x + pd.offsets.BDay(1)
    return x

def night_table(path=TX_CSV, data_dir=DATA):
    """TX night session: FinMind 'after_market' row dated D = the session 15:00 (D-1) .. 05:00 (D), front month =
    the contract with the largest night volume; night_ret = log(night close / previous day-session close of that contract).
    A row dated on a closed day (closed_days) gets the next trading day. FinMind dates the session before an
    announced holiday with the trading day after it (the 10/08 15:00 .. 10/09 05:00 session is dated 10/12), but the typhoon
    closure of 10/23 was announced during the 10/22 session, which therefore kept the date 10/23 instead of 10/27"""
    if not os.path.exists(path):
        return pd.DataFrame({'date': pd.Series(dtype='datetime64[ns]'), 'prev_day': pd.Series(dtype='datetime64[ns]'),
                             'night_ret': pd.Series(dtype=float), 'night_range': pd.Series(dtype=float)})
    tx = pd.read_csv(path, dtype={'contract_date': str})
    tx['date'] = pd.to_datetime(tx.date).astype('datetime64[ns]')
    tx = tx[(tx.futures_id == 'TX') & tx.contract_date.str.fullmatch(r'\d{6}')]
    day = tx[tx.trading_session == 'position'][['date', 'contract_date', 'open', 'close']]
    ngt = tx[(tx.trading_session == 'after_market') & (tx.volume > 0)].copy()
    closed = closed_days(data_dir)
    ngt['moved'] = ngt.date.isin(closed)
    if ngt.moved.any():
        ngt.loc[ngt.moved, 'date'] = [next_trading_day(x, data_dir) for x in ngt.loc[ngt.moved, 'date']]
    # front month = largest night volume; a session FinMind itself dates on that day (a later one) wins over a moved one
    ngt = ngt.sort_values(['date', 'moved', 'volume'], ascending=[True, True, False]).drop_duplicates('date')[['date', 'contract_date', 'open', 'max', 'min', 'close']]
    dd = np.sort(day.date.unique()); i = np.searchsorted(dd, ngt.date.values) - 1
    ngt = ngt[i >= 0].copy(); ngt['prev_day'] = dd[i[i >= 0]]
    N = ngt.merge(day.rename(columns={'date': 'prev_day', 'close': 'prev_close', 'open': 'prev_open'}), on=['prev_day', 'contract_date'], how='left')
    N['night_ret'] = np.log(N.close / N.prev_close); N['night_range'] = (N['max'] - N['min']) / N.prev_close
    return N[['date', 'prev_day', 'night_ret', 'night_range']]

def add_sigma(P):
    P = P.sort_values(['stock_id', 'date']).copy()
    a = P.target_r.abs().clip(upper=0.05)
    P['absr_60'] = a.groupby(P.stock_id).transform(lambda s: s.rolling(60, min_periods=20).mean().shift(1))
    if 'absres_60' not in P:
        P['absres_60'] = P.resid_r.abs().groupby(P.stock_id).transform(lambda s: s.rolling(60, min_periods=20).mean().shift(1))
    return P.sort_values(['date', 'stock_id']).reset_index(drop=True)

def build_core(data_dir=DATA, pred_dates=()):
    """base table + the 5 features of features_v3 (and ranks) + TX night session + sigma columns"""
    from features_v3 import add_v3
    P = E.build_panel(data_dir, pred_dates)
    P['date'] = P['date'].astype('datetime64[ns]'); P['stock_id'] = P.stock_id.astype(str)
    P = add_v3(P, data_dir)
    N = night_table(data_dir=data_dir)
    # FinMind may publish the night session of day D before the day session of D-1; then the newest day
    # session it has is older than D-1 and night_ret would span two days -> missing instead (never happens in 2020-2026)
    dd = np.sort(P.date.unique()); prev = pd.Series(dd[:-1], index=dd[1:])
    bad = N.prev_day.values != N.date.map(prev).values
    N.loc[bad & N.date.isin(dd[1:]).values, ['night_ret', 'night_range']] = np.nan
    P = P.merge(N[['date', 'night_ret', 'night_range']], on='date', how='left')
    return add_sigma(P)


def fix_ex_next(P, data_dir=DATA):
    """ex_next1 of the newest panel day: the panel has no row for the following day, so look the next trading day up in
    the official calendar (data\\ref\\calendar.parquet; Mon-Fri if unreadable) and the ex-dividend table"""
    import features_extra as fe
    last = P.date.max()
    try:
        cal = pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(os.path.join(data_dir, 'ref', 'calendar.parquet')).date)).sort_values()
        nxt = cal[cal > last][0]
    except Exception:
        nxt = last + pd.offsets.BDay(1)
    T = fe.exdiv_table(data_dir)
    ids = set(T.loc[T.date == pd.Timestamp(nxt), 'stock_id'])
    m = P.date == last
    P.loc[m, 'ex_next1'] = P.loc[m, 'stock_id'].isin(ids).astype(float).values
    return P, pd.Timestamp(nxt), sorted(ids)
