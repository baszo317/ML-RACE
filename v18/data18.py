r"""
data18.py -- GRU（M4、M5）和 kernel ridge（M5）的輸入處理。

  grid / raw_tensor   feature 表 -> 日期 x 股票 x feature；GRU 每支股票取最近 20 天
  qn_fit_apply        normal score：每個 feature 用訓練日的分佈（ECDF）轉成標準常態分位數，再套用到所有日期；缺值 = 0
LightGBM 直接用原始值，不經過這一步。產業組 group 在 GRU 拆成 4 個 0/1 的輸入。
"""
import numpy as np
from scipy.special import ndtri


def grid(P):
    days = P.date.drop_duplicates().sort_values().to_numpy(); stocks = np.array(sorted(P.stock_id.unique()))
    di = np.searchsorted(days, P.date.values); si = np.searchsorted(stocks, P.stock_id.values)
    return days, stocks, di, si


def raw_tensor(P, feats):
    days, stocks, di, si = grid(P)
    X = np.full((len(days), len(stocks), len(feats)), np.nan, np.float32)
    X[di, si] = P[feats].to_numpy(np.float32)
    return X


def qn_fit_apply(Xraw, train_days):
    """train_days：訓練日的 row；測試期的值不會影響轉換"""
    out = np.zeros(Xraw.shape, np.float32)
    for j in range(Xraw.shape[2]):
        tr = Xraw[train_days, :, j].ravel(); tr = np.sort(tr[~np.isnan(tr)])
        v = Xraw[:, :, j]
        if len(tr) < 10:
            continue
        ok = ~np.isnan(v)
        lo = np.searchsorted(tr, v[ok], 'left'); hi = np.searchsorted(tr, v[ok], 'right')
        u = np.clip((lo + hi) / (2.0 * len(tr)), 0.5 / len(tr), 1 - 0.5 / len(tr))
        z = np.zeros(v.shape, np.float32); z[ok] = ndtri(u)
        out[:, :, j] = z
    return out
