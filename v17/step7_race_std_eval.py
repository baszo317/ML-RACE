r"""
step7_race_std_eval.py -- 用 race ver（race_std）的驗證標準評估 v17，和 race 版 C.LU 在同一段日期比較。

  python step7_race_std_eval.py
需要 step4（cache\oof17.parquet）、step5（cache\oof17_more.parquet）；有跑過 combo / recent 的話也會一起評估。
輸出 results\race_std_eval.txt、results\race_std_eval_daily.csv

race_std 的標準（race ver\race_std\README_race_std.md、research\rslib.py decide_sd，這裡照抄邏輯）：
  * 期間：D = 2022-01-03 .. 2024-12-31（開發），V = 2025-01-02 .. 2026-11-09（race 版只用一次的驗證期）
  * 決策 SD：每天 Top50 依 score 排序（同分用股票代號），前 25 支猜 1、其餘猜 0；除權息當天、前一天、後一天、後兩天猜 0
  * 沒有 beta 對沖；t 用 Newey-West（5 個 lag）
"""
import json, os, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy.optimize import nnls
import common17 as C

D_RANGE = (pd.Timestamp('2022-01-03'), pd.Timestamp('2024-12-31'))
V_RANGE = (pd.Timestamp('2025-01-02'), pd.Timestamp('2026-11-09'))
RACE = os.path.join(C.ROOT, 'race ver', 'race_std', 'results')


def nw_t(d, lags=5):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; n = len(d)
    e = d - d.mean(); s = e @ e / n
    for L in range(1, lags + 1):
        s += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / n
    return d.mean() / np.sqrt(s / n) if s > 0 else np.nan


def decide_sd(score, INFO, k=25):
    X = INFO.join(score.rename('score'), how='left')
    out = {}
    for d, g in X.groupby(level='date', sort=True):
        if g.score.isna().all():                          # 這天沒有預測（例如 stacking 的第一年）就不算
            continue
        sid = g.index.get_level_values('stock_id').to_numpy()
        sc = np.where(np.isnan(g.score.to_numpy(float)), -np.inf, g.score.to_numpy(float))
        s = -np.ones(len(g))
        s[np.lexsort((sid, -sc))[:min(k, len(g))]] = 1.0
        ex = np.zeros(len(g), bool)
        for col in C.EX4:
            ex |= g[col].to_numpy() == 1
        s[ex] = -1.0
        r = g.target_r.to_numpy(float); ok = ~np.isnan(r)
        if ok.sum():
            out[d] = float((s[ok] * r[ok]).mean() * 1e4)
    return pd.Series(out)


def stack_scores(O, models, block):
    """當天排名 -> NNLS stacking（每個區塊用之前區塊的樣本外預測學權重），和 step4 / step5 相同"""
    E = O.copy()
    R = pd.DataFrame({k: E.groupby('date')[k].rank(pct=True) - 0.5 for k in models})
    u = E.resid_r.clip(-0.05, 0.05).values
    s = pd.Series(np.nan, index=E.index)
    for b in sorted(block.unique())[1:]:
        m = (block < b).values
        w, _ = nnls(R.values[m], u[m])
        s[(block == b).values] = R.values[(block == b).values] @ w
    return s


def main():
    P = C.load_panel(); L = C.labelled(P)
    INFO = P.loc[P.top50.astype(bool), ['date', 'stock_id', 'target_r'] + list(C.EX4)].set_index(['date', 'stock_id']).sort_index()
    res = L[['date', 'stock_id', 'resid_r']]
    scores = {}

    def load(name):
        f = os.path.join(C.CACHE, name)
        if not os.path.exists(f):
            return None
        O = pd.read_parquet(f)
        O['date'] = pd.to_datetime(O.date).astype('datetime64[ns]'); O['stock_id'] = O.stock_id.astype(str)
        return O.merge(res, on=['date', 'stock_id'], how='left')

    def block_of(O):
        return O['block'] if 'block' in O else O.date.dt.year

    O = load('oof17.parquet')
    for k in ('LR', 'RF', 'LGB', 'L2B', 'LGB_ALL'):
        scores[f'v17 {k}'] = O.set_index(['date', 'stock_id'])[k]
    scores['v17 G (STACK, 4 個)'] = pd.Series(stack_scores(O, ['LR', 'RF', 'LGB', 'L2B'], block_of(O)).values,
                                             index=pd.MultiIndex.from_frame(O[['date', 'stock_id']]))
    M = load('oof17_more.parquet')
    if M is not None:
        A = O.merge(M.drop(columns='resid_r'), on=['date', 'stock_id'])
        ms = ['LR', 'RF', 'LGB', 'L2B', 'ET', 'KNN', 'NB', 'MLP', 'SVM', 'RIDGE', 'LGB_DEEP', 'LGB_SHALLOW']
        scores['v17 NNLS 12 個'] = pd.Series(stack_scores(A, ms, block_of(A)).values, index=pd.MultiIndex.from_frame(A[['date', 'stock_id']]))
        scores['v17 LGB_SHALLOW'] = A.set_index(['date', 'stock_id'])['LGB_SHALLOW']
    for tag, label in (('combo', 'v17 combo'), ('recent', 'v17 recent'), ('ext', 'v17 ext')):
        Q = load(f'oof17_{tag}.parquet')
        if Q is not None:
            scores[f'{label} G'] = pd.Series(stack_scores(Q, ['LR', 'RF', 'LGB', 'L2B'], block_of(Q)).values,
                                             index=pd.MultiIndex.from_frame(Q[['date', 'stock_id']]))
            scores[f'{label} LGB'] = Q.set_index(['date', 'stock_id'])['LGB']

    D = pd.DataFrame({k: decide_sd(s.dropna(), INFO) for k, s in scores.items()})
    # race 版的封存結果（同一個決策規則）
    for f, two in (('stage1_D_daily.csv', False), ('stage2_V_daily.csv', True)):
        R = pd.read_csv(os.path.join(RACE, f), header=[0, 1] if two else 0, index_col=0)
        R = R[R.index.astype(str).str.match(r'\d{4}-\d{2}-\d{2}')]
        R.index = pd.to_datetime(R.index)
        for name in ('C.LU', 'U-native'):
            key = (name, 'AR') if two else name
            if key in R.columns:
                s = R[key].astype(float)
                col = f'race {name}'
                D[col] = D[col].combine_first(s) if col in D else s
    D = D.sort_index()
    D.to_csv(f'{C.RES}/race_std_eval_daily.csv')

    lines = ['v17 under the race_std standard: decision = Top25 of Top50 by score + ex-dividend rule, no hedge; NW t (5 lags); bp/day', '']
    for title, (a, b) in (('V = 2025-01-02 .. 2026-11-09（race 版的驗證期）', V_RANGE), ('D = 2022-01-03 .. 2024-12-31（開發期）', D_RANGE)):
        S = D[(D.index >= a) & (D.index <= b)]
        rows = []
        for c in S.columns:
            x = S[c].dropna()
            if not len(x):
                continue
            r = {'method': c, 'days': len(x), 'AR': x.mean(), 'NW t': nw_t(x.values)}
            for y, g in x.groupby(x.index.year):
                r[str(y)] = g.mean()
            if 'race C.LU' in S and c != 'race C.LU':
                d = (S[c] - S['race C.LU']).dropna()
                r['- C.LU'] = d.mean(); r['t'] = nw_t(d.values)
            rows.append(r)
        lines += [f'== {title}', pd.DataFrame(rows).set_index('method').round(2).to_string(), '']
    txt = '\n'.join(lines)
    open(f'{C.RES}/race_std_eval.txt', 'w', encoding='utf-8').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
