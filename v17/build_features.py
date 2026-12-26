r"""
build_features.py -- 建候選 feature 表（581 個），一列是一天的一支股票。

  python build_features.py        寫 v17\cache\panel17.parquet

M2 用其中 C__ 開頭的 169 個（v5re_169）；M3、M4 用 step2、step3 從 581 個選出的 59 個（sel_59，results\ext\selected_features.json）。
M5 的 sel_69 再加上 v22 的 10 個。row D 的 feature 都是 D 日 09:00 前就知道的。

需要的資料：data\（競賽資料，沒有放上來）、v7\data\tx_daily.csv（v7\fetch）、race ver\race_std\ext（fetch_ext.py）、
data\ref 的除權息表（v5\fetch_exdiv.py）和交易日曆。
"""
import os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common17 as C                                                  # noqa: E402
from step6_combo_features import combos                               # noqa: E402
from step8_ext_features import ext_combos                             # noqa: E402


def c_block(P, log=print):
    """C 組 169 個 feature（M2 的 v5re_169）"""
    sys.path.insert(0, os.path.join(C.ROOT, 'race ver', 'race_std', 'research'))
    import build_panel as B
    ids, top50 = B.read_info(C.DATA)
    dates = pd.DatetimeIndex(sorted(P.date.unique())).astype('datetime64[ns]')
    long = B.read_market_long(C.DATA, ids)
    gdf = B.read_global(C.DATA)
    W = B.wide(long, dates, ids)
    G = gdf.set_index('date').reindex(dates).ffill()
    CAL = B.calendar_feats(dates, C.DATA)
    NIGHT = B.tx_night(P).reindex(dates)
    FC, _ = B.feat_C(W, G, CAL, NIGHT, dates, ids, top50)
    grp = P.groupby('stock_id')['group'].last().to_dict()
    FK, _, cov = B.feat_K(W, dates, ids, grp, None, log=log)
    FC = FC.join(FK, how='left')
    idx = pd.MultiIndex.from_arrays([P.date, P.stock_id], names=['date', 'stock_id'])
    return pd.DataFrame(FC.reindex(idx).to_numpy(np.float32), columns=list(FC.columns), index=P.index), cov


def build_panel(log=print):
    t0 = time.time()
    import rolling9 as R9
    from alpha158 import add_alpha158
    P = R9.build_core(C.DATA)
    P['date'] = P['date'].astype('datetime64[ns]'); P['stock_id'] = P.stock_id.astype(str)
    P, _, _ = R9.fix_ex_next(P, C.DATA)
    log(f'core {P.shape}  ({time.time() - t0:.0f}s)')
    CB, _ = c_block(P, log)
    log(f'C block {CB.shape[1]} columns  ({time.time() - t0:.0f}s)')
    P = add_alpha158(P, C.DATA)
    if len(P) != len(CB):
        raise RuntimeError('Alpha158 changed the number of rows')
    P = pd.concat([P.reset_index(drop=True), CB.reset_index(drop=True)], axis=1)
    P = P[P.date >= C.TRAIN_START].reset_index(drop=True)
    fc = C.all_features(P)
    P[fc] = P[fc].astype('float32')
    X = combos(P); X.columns = ['cx_' + k for k in X.columns]                        # step6：組合和它們的當天排名
    R = X.groupby(P.date).rank(pct=True) - 0.5; R.columns = ['xr_' + k for k in X.columns]
    P = pd.concat([P, X.astype('float32'), R.astype('float32')], axis=1)
    K = ext_combos(P); K.columns = ['kx_' + c for c in K.columns]                    # step8：和外部資料的組合
    const = [c for c in K.columns if K.groupby(P.date)[c].nunique().median() <= 1]   # 同一天 100 支都一樣的，不做排名
    stock = [c for c in K.columns if c not in const]
    Rk = K[stock].groupby(P.date).rank(pct=True) - 0.5; Rk.columns = ['xr_' + c for c in stock]
    P = pd.concat([P, K.astype('float32'), Rk.astype('float32')], axis=1)
    log(f'{len(C.all_features(P))} candidate features, {len(P)} rows  ({time.time() - t0:.0f}s)')
    return P


if __name__ == '__main__':
    build_panel().to_parquet(C.PANEL, index=False)
