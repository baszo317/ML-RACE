r"""v22sim.py -- 「相似的日子」：今天早上的狀態 x（美股、日韓、昨天的台股、昨天的個股期貨）和過去每一天的狀態比相似度，用相似度加權平均那些日子每支股票的 e"""
import numpy as np, pandas as pd, feat22 as F1, feat22b as F2


def blocks(R, cut=None):
    """狀態，一類一個表：row D 的值在 D 的 09:00 以前就知道；Y：row D 當天收盤才知道的目標"""
    cal = R['cal']; U = F1.us(cal, cut).fillna(0); G, H = F2.asia(cal, cut); nt, e = R['nt'].sub(R['nt'].mean(axis=1), axis=0), R['e']; bs = R['fpx'] / R['Cl'] - 1; bs = bs.where(bs.abs() < .1); rel = (bs - bs.rolling(20, min_periods=10).mean()).clip(-.03, .03); q = lambda z: z.clip(-.05, .05).shift(1).fillna(0)      # noqa: E731
    f = (R['f_buy'] - R['f_sell']) / R['V']; f = f.rank(axis=1, pct=True) - .5; sd = e.rolling(60, min_periods=20).std().shift(1).clip(lower=.003)
    B = dict(us=U, asia_open=G, asia_prev=H, tw_intra=q(e), tw_night=q(nt), basis=rel.shift(1).fillna(0), foreign=f.shift(1).fillna(0)); return B, dict(clip=e.clip(-.05, .05), rank=e.rank(axis=1, pct=True) - .5, vol=(e / sd).clip(-3, 3))


def standard(X, win=500):
    """每一欄除以自己過去的標準差，再除以欄數的平方根（每一類的份量一樣）"""
    x = X.to_numpy(float); s = X.rolling(win, min_periods=60).std().shift(1).to_numpy(); ok = np.isfinite(s) & (s > 1e-6); z = np.where(ok, x / np.where(ok, s, 1), 0); return np.clip(z, -4, 4) / np.sqrt(np.maximum(ok.sum(1, keepdims=True), 1))


def predict(Z, Y, win=500, mode='cos', start=250, w=None):
    z = np.hstack([a * np.sqrt(v) for a, v in zip(Z, w or [1.] * len(Z))]); n = len(z); y = np.nan_to_num(Y.to_numpy(float))
    if mode != 'dot': z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
    out = np.full(y.shape, np.nan)
    for a in range(start, n, 256):
        b = min(n, a + 256); K = z[a:b] @ z[:b].T; i, j = np.arange(a, b)[:, None], np.arange(b)[None, :]; K = np.where((j < i) & (j >= i - win), K, 0); K = np.maximum(K, 0) if mode == 'pos' else K; out[a:b] = K @ y[:b] / np.maximum(np.abs(K).sum(1, keepdims=True), 1e-9)
    return pd.DataFrame(out, index=Y.index, columns=Y.columns)
