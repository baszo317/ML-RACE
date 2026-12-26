r"""
build_panel.py -- M2 用的 v5re_169（C 組，169 個 feature），每一列是一天的一支股票（100 支）。

  feat_C   129 個：競賽資料（價量、技術指標、法人、外資持股、大盤與美股指數、台指期未平倉）、台指期夜盤、交易日曆
  feat_K    40 個：外部公開資料（ADR、費半與美國產業 ETF、日韓開盤、匯率與美債、融資融券、借券、當沖），由 fetch_ext.py 下載

row D 的每個值都是 D 日 09:00 前就知道的：
  * 個股資料（價量、法人、融資融券、借券、當沖）往後移一個交易日
  * 競賽 global 檔的指數也往後移一列。檔案裡 D 那一列的美股是昨晚的收盤，所以這裡的美股指數是前兩晚的
  * 外部的美國資料（ADR、費半、ETF、匯率、美債、美元）用 D 以前最後一個收盤，也就是昨晚
  * 台指期夜盤用當天 05:00 收盤的那一盤；日經、KOSPI 只用 D 當天 08:00（台北）的開盤
"""
import os, json
import numpy as np, pandas as pd

STD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))                # race ver\race_std

COLS = {'O': 'etl:adj_open', 'H': 'etl:adj_high', 'L': 'etl:adj_low', 'C': 'etl:adj_close', 'V': 'price:成交股數',
        'AMT': 'price:成交金額', 'N': 'price:成交筆數', 'FH': 'foreign_investors_shareholding:全體外資及陸資持股比率',
        'FN': 'institutional_investors_trading_summary:外陸資買賣超股數(不含外資自營商)',
        'TN': 'institutional_investors_trading_summary:投信買賣超股數',
        'DS': 'institutional_investors_trading_summary:自營商買賣超股數(自行買賣)',
        'DH': 'institutional_investors_trading_summary:自營商買賣超股數(避險)',
        'RSI': 'RSI', 'SMA': 'SMA', 'MACD': 'MACD', 'ATR': 'ATR', 'BBU': 'BBANDS_upper', 'BBM': 'BBANDS_mid', 'BBL': 'BBANDS_lower'}


# ------------------------------------------------------------------ raw data
def read_info(data_dir):
    with open(os.path.join(data_dir, 'info.json'), encoding='utf-8') as fh:
        info = json.load(fh)
    return [str(s) for s in info['Top100@Y']], [str(s) for s in info['Top50@Y']]


def read_market_long(data_dir, ids, until=None, blank_last=False):
    """the competition csv files, long format; rows whose prices are the -1 placeholder become missing.
    until / blank_last: truncation test (keep rows <= until; values of the day `until` set to missing)"""
    out = []
    for s in ids:
        df = pd.read_csv(os.path.join(data_dir, 'market', f'{s}.csv'), encoding='utf-8')
        df['date'] = pd.to_datetime(df['date']).astype('datetime64[ns]')
        num = [c for c in df.columns if c != 'date']
        for c in num:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        ph = (df[COLS['O']] == -1) & (df[COLS['C']] == -1)
        df.loc[ph, num] = np.nan
        if until is not None:
            df = df[df.date <= until].copy()
            if blank_last:
                df.loc[df.date == until, num] = np.nan
        df['stock_id'] = s
        out.append(df)
    return pd.concat(out, ignore_index=True)


def read_global(data_dir, until=None, blank_last=False):
    g = pd.read_csv(os.path.join(data_dir, 'global', 'global_data.csv'))
    g['date'] = pd.to_datetime(g['date']).astype('datetime64[ns]')
    for c in g.columns:
        if c != 'date':
            g[c] = pd.to_numeric(g[c], errors='coerce')
            g.loc[g[c] == -1, c] = np.nan
    if until is not None:
        g = g[g.date <= until].copy()
        if blank_last:                               # on day t only the U.S. close of the night before is known
            for c in ('^TWII', '^KS11', 'TX_OI'):
                g.loc[g.date == until, c] = np.nan
    return g.drop_duplicates('date', keep='last').sort_values('date').reset_index(drop=True)


def wide(long, dates, ids):
    W = {}
    for k, c in COLS.items():
        x = long.pivot(index='date', columns='stock_id', values=c) if c in long.columns else pd.DataFrame(index=dates, columns=ids)
        W[k] = x.reindex(index=dates, columns=ids).astype(float)
    return W


# ------------------------------------------------------------------ helpers (wide: rows = dates, columns = stocks)
def rpct(X):
    """cross-sectional percentile rank - 0.5 over the non-missing stocks (-0.5 .. 0.5)"""
    R = X.rank(axis=1, method='average')
    n = X.notna().sum(axis=1)
    return R.sub(1.0).div((n - 1).where(n > 1), axis=0) - 0.5


def rmean(X, k, mp=None):
    return X.rolling(k, min_periods=mp or max(2, k // 2)).mean()


def rstd(X, k, mp=None):
    return X.rolling(k, min_periods=mp or max(3, k // 2)).std()


def rcorr(a, b, k, mp):
    ok = a.notna() & b.notna()
    am, bm = a.where(ok), b.where(ok)
    ma, mb = rmean(am, k, mp), rmean(bm, k, mp)
    c = rmean(am * bm, k, mp) - ma * mb
    va = rmean(am * am, k, mp) - ma * ma
    vb = rmean(bm * bm, k, mp) - mb * mb
    return c / np.sqrt((va * vb).where((va > 1e-14) & (vb > 1e-14)))


def bcast(s, like):
    """a per-date Series as a wide frame shaped like `like`"""
    return pd.DataFrame(np.repeat(s.reindex(like.index).to_numpy(float)[:, None], like.shape[1], axis=1), like.index, like.columns)


def stack(F, prefix):
    """dict name -> wide frame  ->  long frame indexed (date, stock_id) with prefix + name columns"""
    cols = {}
    for k, X in F.items():
        X = X.copy(); X.index.name = 'date'; X.columns.name = 'stock_id'
        try:
            cols[prefix + k] = X.stack(future_stack=True)
        except TypeError:
            cols[prefix + k] = X.stack(dropna=False)
    out = pd.DataFrame(cols)
    out.index.names = ['date', 'stock_id']
    return out


def streak(sign):
    """signed run length of a sign matrix (+1 / -1 / 0 / nan) along rows"""
    A = sign.to_numpy(float); T, N = A.shape
    out = np.full((T, N), np.nan); run = np.zeros(N)
    for t in range(T):
        x = A[t]
        same = (x == np.sign(run)) & (x != 0)
        run = np.where(np.isnan(x), run, np.where(x == 0, 0.0, np.where(same, run + x, x)))
        out[t] = np.where(np.isnan(x), np.nan, run)
    return pd.DataFrame(out, sign.index, sign.columns)


# ------------------------------------------------------------------ trading calendar
def calendar(dates, data_dir):
    """trading days: the panel dates, extended with the official calendar after the last panel date (for month-end and
    settlement-day facts, which are published in advance)"""
    days = pd.DatetimeIndex(dates)
    try:
        cal = pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(os.path.join(data_dir, 'ref', 'calendar.parquet')).date)).astype('datetime64[ns]')
        closed = set()
        f = os.path.join(data_dir, 'ref', 'closures_manual.csv')
        if os.path.exists(f):
            closed = set(pd.to_datetime(pd.read_csv(f, dtype=str)['date'].dropna().str.strip()))
        later = [d for d in cal.sort_values() if d > days.max() and d not in closed]
        days = days.append(pd.DatetimeIndex(later))
    except Exception:
        extra = pd.bdate_range(days.max() + pd.Timedelta(days=1), periods=60)
        days = days.append(extra)
    return pd.DatetimeIndex(sorted(set(days))).astype('datetime64[ns]')


def settle_days(days):
    """TX settlement: third Wednesday of each month; if that is not a trading day, the next trading day"""
    out = []
    dset = days
    for per in pd.period_range(days.min(), days.max(), freq='M'):
        first = per.start_time
        wd = (2 - first.weekday()) % 7
        third = first + pd.Timedelta(days=wd + 14)
        nxt = dset[dset >= third]
        if len(nxt):
            out.append(nxt[0])
    return pd.DatetimeIndex(sorted(set(out)))


def calendar_feats(dates, data_dir):
    days = calendar(dates, data_dir)
    D = pd.DataFrame(index=days)
    s = pd.Series(days, index=days)
    prev = s.shift(1)
    D['dow'] = days.weekday.astype(float)
    D['month'] = days.month.astype(float)
    D['dom'] = days.day.astype(float)
    D['gap_days'] = (s - prev).dt.days.astype(float)
    nb = [len(pd.bdate_range(p + pd.Timedelta(days=1), d - pd.Timedelta(days=1))) if pd.notna(p) else 0 for p, d in zip(prev, days)]
    D['post_holiday'] = (np.asarray(nb) > 0).astype(float)
    mon = days.to_period('M')
    rk = s.groupby(mon).rank(method='first')
    rk_desc = s.groupby(mon).rank(method='first', ascending=False)
    D['tom_first2'] = (rk <= 2).astype(float).values
    D['is_month_first_bd'] = (rk == 1).astype(float).values
    D['is_month_last_bd'] = (rk_desc == 1).astype(float).values
    q = days.to_period('Q')
    D['is_quarter_last_bd'] = (s.groupby(q).rank(method='first', ascending=False) == 1).astype(float).values
    st = settle_days(days)
    D['settle_day'] = days.isin(st).astype(float)
    pos = np.arange(len(days))
    st_pos = np.searchsorted(days.values, st.values)
    nxt = np.searchsorted(st_pos, pos)                    # index of the first settlement position >= pos
    D['bdays_to_settle'] = np.where(nxt < len(st_pos), st_pos[np.minimum(nxt, len(st_pos) - 1)] - pos, np.nan).astype(float)
    return D.reindex(pd.DatetimeIndex(dates))


# ------------------------------------------------------------------ 競賽資料、夜盤、日曆（129 個）
def feat_C(W, G, CAL, NIGHT, dates, ids, top50):
    O, H, Lo, C, V, AMT, N = W['O'], W['H'], W['L'], W['C'], W['V'], W['AMT'], W['N']
    r = C / O - 1
    cc = C / C.shift(1) - 1
    gap = O / C.shift(1) - 1
    hl = (H - Lo).where((H - Lo) > 0)
    A = {}
    A['kmid'] = (C - O) / O; A['klen'] = (H - Lo) / O; A['kup'] = (H - np.maximum(O, C)) / O
    A['klow'] = (np.minimum(O, C) - Lo) / O; A['ksft'] = (2 * C - H - Lo) / O; A['kmid2'] = (C - O) / hl
    A['ret1'] = cc
    for k in (5, 10, 20, 60):
        A[f'roc_{k}'] = C / C.shift(k) - 1
        A[f'ma_bias_{k}'] = C / rmean(C, k, k) - 1
        lo, hi = Lo.rolling(k, min_periods=k).min(), H.rolling(k, min_periods=k).max()
        A[f'rsv_{k}'] = (C - lo) / (hi - lo).where((hi - lo) > 0)
    B13 = ['ret1'] + [f'{p}_{k}' for p in ('roc', 'ma_bias', 'rsv') for k in (5, 10, 20, 60)]
    for k in (5, 20, 60):
        A[f'std_{k}'] = rstd(cc, k)
        A[f'range_{k}'] = rmean((H - Lo) / C, k)
    A['std_ratio_5_20'] = A['std_5'] / A['std_20'].where(A['std_20'] > 0)
    A['atr_rel'] = W['ATR'] / C
    A['bb_width'] = (W['BBU'] - W['BBL']) / W['BBM']
    lv = np.log(V.where(V > 0))
    A['vchg_1'] = lv - lv.shift(1)
    for k in (5, 20, 60):
        A[f'vrel_{k}'] = V / rmean(V, k)
    A['amt_rel20'] = AMT / rmean(AMT, 20)
    size = AMT / N.where(N > 0)
    A['size_rel20'] = size / rmean(size, 20)
    A['corr_rv_20'] = rcorr(cc, lv, 20, 10)
    vol = V.where(V > 0)
    nets = {'f_net': W['FN'], 'trust_net': W['TN'], 'dself_net': W['DS'], 'dhedge_net': W['DH']}
    for k, x in nets.items():
        A[k] = x / vol
        A[f'{k}_5'] = x.rolling(5, min_periods=3).sum() / vol.rolling(5, min_periods=3).sum()
        A[f'{k}_20'] = x.rolling(20, min_periods=10).sum() / vol.rolling(20, min_periods=10).sum()
    inst = W['FN'] + W['TN'] + W['DS'] + W['DH']
    A['inst'] = inst / vol
    A['inst_5'] = inst.rolling(5, min_periods=3).sum() / vol.rolling(5, min_periods=3).sum()
    A['f_streak'] = streak(np.sign(W['FN']))
    fh = W['FH'].ffill()
    A['fhold'] = fh; A['fhold_d1'] = fh - fh.shift(1); A['fhold_d5'] = fh - fh.shift(5); A['fhold_d20'] = fh - fh.shift(20)
    A['rsi'] = W['RSI']; A['rsi_chg5'] = W['RSI'] - W['RSI'].shift(5)
    A['macd_rel'] = W['MACD'] / C; A['sma_bias'] = C / W['SMA'] - 1
    A['bb_pctb'] = (C - W['BBL']) / (W['BBU'] - W['BBL']).where((W['BBU'] - W['BBL']).abs() > 0)
    for k in (5, 20, 60):
        A[f'intra_mean_{k}'] = rmean(r, k)
    A['up_rate_20'] = rmean((r > 0).astype(float).where(r.notna()), 20)
    A['intra_std_20'] = rstd(r, 20)
    A['intra_sharpe_20'] = A['intra_mean_20'] / A['intra_std_20'].where(A['intra_std_20'] > 0)
    A['gap'] = gap
    A['gap_mean_5'] = rmean(gap, 5); A['gap_mean_20'] = rmean(gap, 20)
    A['gap_intra_corr_60'] = rcorr(gap, r, 60, 30)
    lag = {k: X.shift(1) for k, X in A.items()}
    F = dict(lag)
    for k in B13:                                                      # H: ranks of B in the 100
        F['rank_' + k] = rpct(lag[k])
    t50 = [s for s in ids if s in set(top50)]
    day = pd.DataFrame(index=r.index)
    day['mkt_kmid'] = lag['kmid'][t50].mean(axis=1)
    day['mkt_ret1'] = lag['ret1'][t50].mean(axis=1)
    day['mkt_up_ratio'] = (lag['kmid'][t50] > 0).astype(float).where(lag['kmid'][t50].notna()).mean(axis=1)
    day['mkt_f_net'] = lag['f_net'][t50].mean(axis=1)
    F['kmid_vs_mkt'] = lag['kmid'].sub(day['mkt_kmid'], axis=0)
    F['ret1_vs_mkt'] = lag['ret1'].sub(day['mkt_ret1'], axis=0)
    # G：競賽 global 檔，往後移一列
    g = pd.DataFrame(index=r.index)
    for nm, col in (('ixic', '^IXIC'), ('gspc', '^GSPC'), ('twii', '^TWII'), ('ks11', '^KS11')):
        x = G[col]; rr = x.pct_change(fill_method=None)
        g[f'{nm}_ret1'] = rr; g[f'{nm}_ret5'] = x.pct_change(5, fill_method=None); g[f'{nm}_ret20'] = x.pct_change(20, fill_method=None)
        g[f'{nm}_ma20_bias'] = x / x.rolling(20, min_periods=10).mean() - 1
        g[f'{nm}_std20'] = rr.rolling(20, min_periods=10).std()
    g['vix'] = G['^VIX']; g['vix_chg1'] = G['^VIX'].pct_change(fill_method=None)
    g['vix_rel20'] = G['^VIX'] / G['^VIX'].rolling(20, min_periods=10).mean() - 1
    oi = G['TX_OI']
    g['txoi_chg1'] = (oi - oi.shift(1)) / 1e4; g['txoi_chg5'] = (oi - oi.shift(5)) / 1e4
    g['txoi_z20'] = (oi - oi.rolling(20, min_periods=10).mean()) / oi.rolling(20, min_periods=10).std()
    g['us_minus_tw_ret1'] = g['gspc_ret1'] - g['twii_ret1']
    g = g.shift(1)
    s = pd.Series(r.index, index=r.index)
    g['staleness_days'] = (s - s.shift(1)).dt.days.astype(float)
    for k in g.columns:
        day[k] = g[k]
    for k in ('dow', 'month', 'dom', 'gap_days', 'is_month_last_bd'):              # I (lag 0)
        day['I_' + k] = CAL[k]
    day['is_settle_day'] = CAL['settle_day']; day['bdays_to_settle'] = CAL['bdays_to_settle']   # M_cal (lag 0)
    day['M_is_month_last_bd'] = CAL['is_month_last_bd']; day['is_month_first_bd'] = CAL['is_month_first_bd']
    day['is_quarter_last_bd'] = CAL['is_quarter_last_bd']
    day['tx_night_ret'] = NIGHT['night_ret']; day['tx_night_absret'] = NIGHT['night_ret'].abs()   # K_pre night (lag 0)
    day['tx_night_range'] = NIGHT['night_range']
    for k in day.columns:
        F[k] = bcast(day[k], r)
    return stack(F, 'C__'), list(day.columns)


# ------------------------------------------------------------------ 外部公開資料（40 個）
EXT = os.environ.get('RACE_EXT', os.path.join(STD, 'ext'))            # fetch_ext.py 的輸出
ADR = {'2330': ('TSM', 5.0), '2303': ('UMC', 5.0), '3711': ('ASX', 2.0), '2412': ('CHT', 10.0)}
ETF_RULES = [(('半導體',), 'SOXX'), (('金融', '保險'), 'XLF'), (('電腦', '電子零組件', '光電', '其他電子', '電子通路', '資訊服務', '通信網路'), 'XLK'),
             (('水泥', '塑膠', '鋼鐵', '化學', '玻璃', '造紙'), 'XLB'), (('航運',), 'IYT'), (('食品',), 'XLP'),
             (('汽車', '貿易百貨', '紡織', '橡膠', '居家生活', '運動休閒', '觀光'), 'XLY'), (('電機', '電器電纜', '建材營造'), 'XLI'),
             (('油電燃氣',), 'XLE'), (('生技醫療',), 'XLV')]
CARRIERS = {'2412': 'XLC', '3045': 'XLC', '4904': 'XLC'}
K_STOCK = ['adr_ret_1', 'adr_prem', 'adr_prem_chg_1', 'adr_prem_z20', 'sector_ret_1', 'sector_ret_5', 'sector_rel_1',
           'margin_chg_vol', 'margin_util', 'margin_chg5', 'short_chg_vol', 'short_margin_ratio', 'short_chg5', 'offset_vol',
           'sbl_sell_vol', 'sbl_bal_v20', 'sbl_chg_vol', 'sbl_chg5_v20', 'daytrade_ratio', 'daytrade_ratio_rel20', 'daytrade_imb',
           'rank_margin_chg_vol', 'rank_sbl_sell_vol', 'rank_daytrade_ratio']
K_DAY = ['n225_gap', 'ks11_gap', 'asia_gap_mean', 'sox_ret_1', 'sox_ret_5', 'sox_rel_ixic_1', 'tsm_ret_1', 'K_adr_prem',
         'K_adr_prem_chg_1', 'K_adr_prem_z20', 'twd_ret_1', 'twd_ret_5', 'tnx_chg_1', 'tnx_chg_5', 'dxy_ret_1', 'dxy_ret_5']


def yahoo_series(sym, until=None):
    f = os.path.join(EXT, 'yahoo', sym.replace('^', 'IDX_').replace('=', '_') + '.csv')
    if not os.path.exists(f):
        return None
    y = pd.read_csv(f)
    y['date'] = pd.to_datetime(y['date']).astype('datetime64[ns]')
    y = y.dropna(subset=['close']).drop_duplicates('date', keep='last').set_index('date').sort_index()
    if until is not None:
        y = y[y.index <= until]
    return y


def asof_before(s, dates):
    """value of the last observation of s dated strictly before each date (s: Series on its own dates)"""
    if s is None or len(s) == 0:
        return pd.Series(np.nan, index=dates)
    s = s.sort_index()
    i = np.searchsorted(s.index.values, pd.DatetimeIndex(dates).values, side='left') - 1
    v = np.where(i >= 0, s.to_numpy(float)[np.maximum(i, 0)], np.nan)
    return pd.Series(v, index=dates)


def asof_on_or_before(s, dates):
    s = s.sort_index()
    i = np.searchsorted(s.index.values, pd.DatetimeIndex(dates).values, side='right') - 1
    return pd.Series(np.where(i >= 0, s.to_numpy(float)[np.maximum(i, 0)], np.nan), index=dates)


def adr_premium(adr, tw, fx, ratio):
    """premium on the ADR's own (U.S.) dates: ADR close x USD/TWD / (ratio x Taiwan close of the same or earlier day) - 1"""
    if adr is None or tw is None or fx is None:
        return None
    d = adr.index
    p = adr['close'] * asof_on_or_before(fx['close'], d).values / (ratio * asof_on_or_before(tw['close'], d).values) - 1
    p = p.replace([np.inf, -np.inf], np.nan)
    return pd.DataFrame({'prem': p, 'chg_1': p - p.shift(1),
                         'z20': (p - p.rolling(20, min_periods=10).mean()) / p.rolling(20, min_periods=10).std()})


def us_ret(y, k):
    return None if y is None else y['close'] / y['close'].shift(k) - 1


def industry_etf(ids, top_group, log=print):
    """FinMind TaiwanStockInfo can list several categories per stock (e.g. 2330: 半導體業 and 電子工業); the first rule of
    ETF_RULES matched by any of them wins; no match -> the 4 groups of comp_features (0 fin, 1 semi, 2 electronics, 3 other)"""
    f = os.path.join(EXT, 'finmind', 'TaiwanStockInfo.csv')
    cats = {}
    if os.path.exists(f):
        I = pd.read_csv(f, dtype={'stock_id': str})
        for sid, g in I.groupby('stock_id'):
            cats[sid] = [c for c in g['industry_category'].astype(str).unique() if c and c != 'nan' and 'ETF' not in c]
    out, how = {}, {}
    for s in ids:
        if s in CARRIERS:
            out[s] = CARRIERS[s]; how[s] = 'carrier'; continue
        cs = cats.get(s, [])
        etf = next((e for keys, e in ETF_RULES if any(k in c for c in cs for k in keys)), None)
        if etf is None:
            etf = {0: 'XLF', 1: 'SOXX', 2: 'XLK'}.get(top_group.get(s), 'SPY'); how[s] = 'group'
        else:
            how[s] = 'category'
        out[s] = etf
    log('sector ETF map: ' + ', '.join(f'{e} {sum(1 for v in out.values() if v == e)}' for e in sorted(set(out.values())))
        + f'; by category {sum(1 for v in how.values() if v == "category")}, by group {sum(1 for v in how.values() if v == "group")}')
    return out


def finmind_wide(ds, ids, dates, cols, until=None):
    W = {c: pd.DataFrame(np.nan, index=dates, columns=ids) for c in cols}
    for s in ids:
        f = os.path.join(EXT, 'finmind', ds, f'{s}.csv')
        if not os.path.exists(f):
            continue
        x = pd.read_csv(f)
        if not len(x) or 'date' not in x.columns:
            continue
        x['date'] = pd.to_datetime(x['date']).astype('datetime64[ns]')
        if until is not None:
            x = x[x.date < until]                          # published after the close: never the day itself
        x = x.drop_duplicates('date', keep='last').set_index('date')
        for c in cols:
            if c in x.columns:
                W[c][s] = pd.to_numeric(x[c], errors='coerce').reindex(dates)
    return W


def unit_factor(ratio_median, name, log, expect_lo=0.005):
    """FinMind unit check: if the typical ratio to shares traded is tiny, the data are in lots"""
    if not np.isfinite(ratio_median):
        log(f'unit check {name}: no data'); return 1.0
    f = 1000.0 if ratio_median < expect_lo else 1.0
    log(f'unit check {name}: median ratio to shares traded {ratio_median:.4g} -> factor {f:g}')
    return f


def feat_K(W, dates, ids, top_group, until=None, log=print):
    r_like = W['C']
    F, day = {}, pd.DataFrame(index=dates)
    ys = {k: yahoo_series(k, until) for k in ('TSM', 'UMC', 'ASX', 'CHT', '2330.TW', '2303.TW', '3711.TW', '2412.TW', '^SOX',
                                               '^N225', '^KS11', '^IXIC', 'TWD=X', '^TNX', 'DX-Y.NYB', 'SPY', 'SOXX', 'XLK',
                                               'XLF', 'XLB', 'XLI', 'XLP', 'XLY', 'XLE', 'XLV', 'XLC', 'IYT')}
    missing = [k for k, v in ys.items() if v is None]
    if missing:
        log(f'K: Yahoo files missing -> those features are missing values: {missing}')
    for nm, sym in (('n225_gap', '^N225'), ('ks11_gap', '^KS11')):
        y = ys[sym]
        if y is None:
            day[nm] = np.nan; continue
        g = (y['open'] / y['close'].shift(1) - 1).where(y['open'] > 0)
        if until is not None:
            g = g[g.index <= until]
        day[nm] = g.reindex(dates).values                  # the opening of day t itself (08:00 Taipei)
    day['asia_gap_mean'] = day[['n225_gap', 'ks11_gap']].mean(axis=1)
    sox1, sox5, ixic1 = us_ret(ys['^SOX'], 1), us_ret(ys['^SOX'], 5), us_ret(ys['^IXIC'], 1)
    day['sox_ret_1'] = asof_before(sox1, dates).values
    day['sox_ret_5'] = asof_before(sox5, dates).values
    day['sox_rel_ixic_1'] = (asof_before(sox1, dates) - asof_before(ixic1, dates)).values
    day['tsm_ret_1'] = asof_before(us_ret(ys['TSM'], 1), dates).values
    prem = {s: adr_premium(ys[a], ys[s + '.TW'], ys['TWD=X'], ratio) for s, (a, ratio) in ADR.items()}
    pt = prem['2330']
    for k, c in (('K_adr_prem', 'prem'), ('K_adr_prem_chg_1', 'chg_1'), ('K_adr_prem_z20', 'z20')):
        day[k] = asof_before(pt[c], dates).values if pt is not None else np.nan
    for nm, sym, kind in (('twd', 'TWD=X', 'ret'), ('tnx', '^TNX', 'chg'), ('dxy', 'DX-Y.NYB', 'ret')):
        y = ys[sym]
        for k in (1, 5):
            col = f'{nm}_{kind}_{k}'
            if y is None:
                day[col] = np.nan
            elif kind == 'ret':
                day[col] = asof_before(y['close'] / y['close'].shift(k) - 1, dates).values
            else:
                day[col] = asof_before(y['close'] - y['close'].shift(k), dates).values
    for k in K_DAY:
        F[k] = bcast(day[k], r_like)
    # K_pre_stk
    nan = pd.DataFrame(np.nan, index=dates, columns=ids)
    for k in ('adr_ret_1', 'adr_prem', 'adr_prem_chg_1', 'adr_prem_z20'):
        F[k] = nan.copy()
    for s, (a, ratio) in ADR.items():
        if s not in ids:
            continue
        F['adr_ret_1'][s] = asof_before(us_ret(ys[a], 1), dates).values
        if prem[s] is not None:
            F['adr_prem'][s] = asof_before(prem[s]['prem'], dates).values
            F['adr_prem_chg_1'][s] = asof_before(prem[s]['chg_1'], dates).values
            F['adr_prem_z20'][s] = asof_before(prem[s]['z20'], dates).values
    emap = industry_etf(ids, top_group, log)
    spy1 = asof_before(us_ret(ys['SPY'], 1), dates)
    for k in ('sector_ret_1', 'sector_ret_5', 'sector_rel_1'):
        F[k] = nan.copy()
    for s in ids:
        y = ys.get(emap[s])
        if y is None:
            continue
        r1 = asof_before(us_ret(y, 1), dates)
        F['sector_ret_1'][s] = r1.values
        F['sector_ret_5'][s] = asof_before(us_ret(y, 5), dates).values
        F['sector_rel_1'][s] = (r1 - spy1).values
    # T1_chip (FinMind, as of the close of d, then shifted one day)
    V = W['V'].where(W['V'] > 0)
    M = finmind_wide('TaiwanStockMarginPurchaseShortSale', ids, dates, ['MarginPurchaseTodayBalance', 'MarginPurchaseYesterdayBalance',
                     'MarginPurchaseLimit', 'ShortSaleTodayBalance', 'ShortSaleYesterdayBalance', 'OffsetLoanAndShort'], until)
    S = finmind_wide('TaiwanDailyShortSaleBalances', ids, dates, ['SBLShortSalesShortSales', 'SBLShortSalesCurrentDayBalance',
                     'SBLShortSalesPreviousDayBalance', 'MarginShortSalesCurrentDayBalance'], until)
    D = finmind_wide('TaiwanStockDayTrading', ids, dates, ['Volume', 'BuyAmount', 'SellAmount'], until)
    mb, sb = M['MarginPurchaseTodayBalance'], M['ShortSaleTodayBalance']
    um = unit_factor(float(np.nanmedian((mb / V).to_numpy())), 'margin balance', log)
    us_ = unit_factor(float(np.nanmedian((S['SBLShortSalesCurrentDayBalance'] / V.rolling(20, min_periods=10).mean()).to_numpy())), 'SBL balance', log)
    ud = unit_factor(float(np.nanmedian((D['Volume'] / V).to_numpy())), 'day-trade volume', log)
    v5 = V.rolling(5, min_periods=3).sum(); v20 = V.rolling(20, min_periods=10).mean()
    A = {}
    A['margin_chg_vol'] = (mb - M['MarginPurchaseYesterdayBalance']) * um / V
    A['margin_util'] = mb / M['MarginPurchaseLimit'].where(M['MarginPurchaseLimit'] > 0)
    A['margin_chg5'] = (mb - mb.shift(5)) * um / v5
    A['short_chg_vol'] = (sb - M['ShortSaleYesterdayBalance']) * um / V
    A['short_margin_ratio'] = sb / mb.where(mb > 0)
    A['short_chg5'] = (sb - sb.shift(5)) * um / v5
    A['offset_vol'] = M['OffsetLoanAndShort'] * um / V
    sbl = S['SBLShortSalesCurrentDayBalance']
    A['sbl_sell_vol'] = S['SBLShortSalesShortSales'] * us_ / V
    A['sbl_bal_v20'] = sbl * us_ / v20
    A['sbl_chg_vol'] = (sbl - S['SBLShortSalesPreviousDayBalance']) * us_ / V
    A['sbl_chg5_v20'] = (sbl - sbl.shift(5)) * us_ / v20
    dr = D['Volume'] * ud / V
    A['daytrade_ratio'] = dr
    A['daytrade_ratio_rel20'] = dr / dr.rolling(20, min_periods=10).mean()
    A['daytrade_imb'] = (D['BuyAmount'] - D['SellAmount']) / (D['BuyAmount'] + D['SellAmount']).where((D['BuyAmount'] + D['SellAmount']) > 0)
    for k, X in A.items():
        F[k] = X.replace([np.inf, -np.inf], np.nan).shift(1)
    F['rank_margin_chg_vol'] = rpct(F['margin_chg_vol'])
    F['rank_sbl_sell_vol'] = rpct(F['sbl_sell_vol'])
    F['rank_daytrade_ratio'] = rpct(F['daytrade_ratio'])
    cov = {k: float(F[k].notna().to_numpy().mean()) for k in K_STOCK + K_DAY}
    log('K coverage (share of non-missing rows): ' + ', '.join(f'{k} {v:.2f}' for k, v in cov.items()))
    return stack({k: F[k] for k in K_STOCK + K_DAY}, 'C__'), list(K_DAY), cov


# ------------------------------------------------------------------ 台指期夜盤（v9\rolling9 的欄位）


def tx_night(P):
    n = P.groupby('date')[['night_ret', 'night_range']].first()
    n.index = pd.DatetimeIndex(n.index).astype('datetime64[ns]')
    return n
