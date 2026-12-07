r"""
step4_walkforward.py -- 用選好的 feature 建幾個簡單的 base model，再用 linear boosting / stacking 合成，walk-forward 評估。

  python step4_walkforward.py
輸入 cache\panel17.parquet、results\selected_features.json。
輸出：
  cache\oof17.parquet         每個 base model 在 2022..2026 每一天、每支股票的樣本外預測
  results\v17_daily.csv       每個方法每天的 AR（bp）
  results\v17_summary.txt     總表（含和 v9 / v11 / W0 的比較）
  results\l2boost_path.csv    linear boosting 每一步選了哪個 feature
  results\stack_weights.csv   stacking 每一年的權重

Walk-forward（不偷看未來）：預測 Y 年時，所有模型只用 Y 年 1/1 以前的資料訓練（擴張窗，起點 2020-03-02），
每年重訓一次。Label = 贏過當天 100 支平均（y_resid / e），樣本權重 min(|e|, 5%)。

Base model（全部只用 selected_features.json 的 feature）：
  LR      logistic regression（L2，C = 1；feature 先在訓練期截 1%/99% 再標準化）
  RF      Random Forest（300 棵、葉子至少 500 個樣本、每棵一半 row）
  LGB     LightGBM（和 production lgb_res 相同參數；用訓練窗最後 120 天 early stopping，再全部重訓）
  L2B     componentwise linear L2-Boosting（linear boosting）：每一步只挑「一個」feature 的當天排名，
          對目前的殘差做最小平方，往那個方向走一小步（nu = 0.05）。步數 M 用 2020-2023 訓練、2024 驗證選一次後固定。
對照：
  LGB_ALL LightGBM 用全部 278 個 feature（不做 feature selection），看篩選有沒有幫助。
合成：
  EQ      4 個 base model 的當天排名直接平均
  STACK   stacking：用 2022 到 Y−1 年的樣本外預測，做 e ≈ sum_k w_k * rank_k（w_k >= 0，NNLS），權重拿去預測 Y 年
決策（和 W0 一樣）：score > 0 猜 1，除權息前後猜 0，beta 對沖 lambda = 0.5；也報告不對沖（lambda = 1）。
"""
import json, time, warnings
import numpy as np, pandas as pd
from scipy.optimize import nnls
import common17 as C

warnings.filterwarnings('ignore')
BASE = ['LR', 'RF', 'LGB', 'L2B']
NU = 0.05
M_MAX = 3000
RF_PARAMS = dict(n_estimators=300, min_samples_leaf=500, max_features='sqrt', max_samples=0.5, n_jobs=-1)
LGB_PRM = dict(objective='binary', learning_rate=0.02, num_leaves=15, min_data_in_leaf=500, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=C.SEED)


# ------------------------------------------------------------------ base models
def fit_lr(T, feats):
    from sklearn.linear_model import LogisticRegression
    lo, hi = T[feats].quantile(0.01), T[feats].quantile(0.99)
    Z = T[feats].clip(lo, hi, axis=1); mu, sd = Z.mean(), Z.std().replace(0, 1)
    X = ((Z - mu) / sd).fillna(0).values
    m = LogisticRegression(C=1.0, max_iter=2000).fit(X, T.y_resid.astype(int), sample_weight=C.sample_weight(T.resid_r.values))
    return lambda D: m.predict_proba(((D[feats].clip(lo, hi, axis=1) - mu) / sd).fillna(0).values)[:, 1]


def fit_rf(T, feats):
    from sklearn.ensemble import RandomForestClassifier
    med = T[feats].median()
    m = RandomForestClassifier(random_state=C.SEED, **RF_PARAMS).fit(
        T[feats].fillna(med).values.astype(np.float32), T.y_resid.astype(int), sample_weight=C.sample_weight(T.resid_r.values))
    return lambda D: m.predict_proba(D[feats].fillna(med).values.astype(np.float32))[:, 1]


def fit_lgb(T, feats):
    import lightgbm as lgb
    dd = np.sort(T.date.unique()); cut = dd[-120]
    a, b = T[T.date < cut], T[T.date >= cut]
    ds = lambda D: lgb.Dataset(D[feats].values, D.y_resid.astype(int).values, weight=C.sample_weight(D.resid_r.values),
                               free_raw_data=False)
    tr = ds(a)
    m = lgb.train(LGB_PRM, tr, 1000, valid_sets=[ds(b)], callbacks=[lgb.early_stopping(100, verbose=False)])
    n = max(m.best_iteration, 20)
    m = lgb.train(LGB_PRM, ds(T), n)
    return (lambda D: m.predict(D[feats].values)), n


def l2boost_path(R, u, m_max=M_MAX, nu=NU):
    """componentwise linear L2-Boosting。R：feature 的當天排名（n x p），u：目標（截尾後的 e）。
    回傳每一步選的 feature 和係數；第 m 步之後的模型 = 前 m 步的係數加總"""
    R = np.asarray(R, float); res = np.asarray(u, float).copy()
    ss = (R ** 2).sum(0); ss[ss == 0] = np.inf
    steps = []
    for _ in range(m_max):
        b = R.T @ res / ss                                   # 每個 feature 單獨對殘差做最小平方的斜率
        gain = b ** 2 * ss                                   # 殘差平方和會下降多少
        j = int(np.argmax(gain))
        res -= nu * b[j] * R[:, j]
        steps.append((j, nu * b[j]))
    return steps


def coef_at(steps, p, m):
    c = np.zeros(p)
    for j, b in steps[:m]:
        c[j] += b
    return c


def target_e(D):
    return D.resid_r.clip(-0.05, 0.05).values


def daily_ic(score, D):
    x = pd.DataFrame({'d': D.date.values, 's': score, 'e': D.resid_r.values})
    return x.groupby('d').apply(lambda g: g.s.corr(g.e, method='spearman')).mean()


# ------------------------------------------------------------------ main
def zscore_panel(P, cols):
    """標準化（z-score），每個 feature 只用 row D 當下已知的資料，不會偷看未來：
      * 個股 feature：當天 100 支的 cross-sectional z-score = (x - 當天平均) / 當天標準差，截在 [-3, 3]，缺值補 0
      * 同一天 100 支都一樣的 feature（美股、夜盤、日曆…）：當天 z-score 會變成 0，所以改用時間序列 z-score
        = (x - 過去 250 天平均) / 過去 250 天標準差（只用 D 和 D 以前），截在 [-3, 3]"""
    P = P.copy()
    g = P.groupby('date')
    nun = g[cols].nunique().median()
    const = [c for c in cols if nun[c] <= 1]; xs = [c for c in cols if c not in const]
    mu, sd = g[xs].transform('mean'), g[xs].transform('std')
    P[xs] = ((P[xs] - mu) / sd.where(sd > 0)).clip(-3, 3).fillna(0.0).astype('float32')
    if const:
        Dd = g[const].first().sort_index()
        m = Dd.rolling(250, min_periods=60).mean(); s_ = Dd.rolling(250, min_periods=60).std()
        Z = ((Dd - m) / s_.where(s_ > 0)).clip(-3, 3)
        P = P.drop(columns=const).merge(Z.reset_index(), on='date', how='left')
        P[const] = P[const].fillna(0.0).astype('float32')
    print(f'z-score: {len(xs)} cross-sectional, {len(const)} day-constant (250-day time-series z)')
    return P


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--norm', choices=['raw', 'z'], default='raw')
    NORM = ap.parse_args().norm
    TAG = '' if NORM == 'raw' else '_z'
    t0 = time.time()
    P = C.load_panel()
    if NORM == 'z':
        P = zscore_panel(P, C.all_features(P))
    L = C.labelled(P)
    feats = json.load(open(f'{C.RES}/selected_features.json'))['features']
    allf = C.all_features(P)
    print(f'{len(feats)} selected features: {feats}')

    # L2-Boosting 的步數：用和 feature selection 相同的 SEL_TRAIN / SEL_VAL 選一次，之後固定
    T, V = C.period(L, *C.SEL_TRAIN), C.period(L, *C.SEL_VAL)
    RT, RV = C.daily_rank(T, feats).values, C.daily_rank(V, feats).values
    steps = l2boost_path(RT, target_e(T))
    grid = [25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000]
    ics = {m: daily_ic(RV @ coef_at(steps, len(feats), m), V) for m in grid}
    M_BEST = max(ics, key=ics.get)
    print('L2B validation IC by M: ' + ', '.join(f'{m}:{v:.4f}' for m, v in ics.items()) + f' -> M = {M_BEST}')

    oof = []
    path_rows = []
    for bi, (Y, b0, b1) in enumerate(C.WF_BLOCKS):
        tr = L[(L.date >= C.TRAIN_START) & (L.date < b0)]
        te = P[(P.date >= b0) & (P.date <= b1)]
        te = te[te.target_r.notna()]
        out = te[['date', 'stock_id']].copy(); out['block'] = bi
        out['LR'] = fit_lr(tr, feats)(te)
        out['RF'] = fit_rf(tr, feats)(te)
        f, n1 = fit_lgb(tr, feats); out['LGB'] = f(te)
        f, n2 = fit_lgb(tr, allf); out['LGB_ALL'] = f(te)
        st = l2boost_path(C.daily_rank(tr, feats).values, target_e(tr), m_max=M_BEST)
        c = coef_at(st, len(feats), M_BEST)
        out['L2B'] = C.daily_rank(te, feats).values @ c
        for k, f_ in enumerate(feats):
            path_rows.append({'year': Y, 'feature': f_, 'coef_bp_per_rank': c[k] * 1e4,
                              'times_chosen': sum(1 for j, _ in st if j == k)})
        oof.append(out)
        print(f'{Y}: train {tr.date.min().date()}..{tr.date.max().date()} ({len(tr)} rows), test {len(te)} rows, '
              f'LGB rounds {n1}, LGB_ALL rounds {n2}  ({time.time() - t0:.0f}s)')
    O = pd.concat(oof, ignore_index=True)
    vtag = '_' + C.VARIANT if C.VARIANT else ''
    O.to_parquet(f'{C.CACHE}/oof17{TAG}{vtag}.parquet', index=False)
    pd.DataFrame(path_rows).to_csv(f'{C.RES}/l2boost_path{TAG}.csv', index=False)

    # 每個 base model 轉成當天排名（-0.5..0.5），合成
    E = O.merge(L[['date', 'stock_id', 'resid_r']], on=['date', 'stock_id'], how='left')
    for k in BASE + ['LGB_ALL']:
        E['r_' + k] = E.groupby('date')[k].rank(pct=True) - 0.5
    E['EQ'] = E[['r_' + k for k in BASE]].mean(axis=1)
    E['STACK'] = np.nan
    wrows = []
    for bi, (Y, b0, b1) in list(enumerate(C.WF_BLOCKS))[1:]:
        fit = E[E.block < bi]
        A = fit[['r_' + k for k in BASE]].values; u = fit.resid_r.clip(-0.05, 0.05).values
        w, _ = nnls(A, u)
        m = E.block == bi
        E.loc[m, 'STACK'] = E.loc[m, ['r_' + k for k in BASE]].values @ w
        wrows.append({'year': Y, 'fit_blocks': f'{C.WF_BLOCKS[0][0]}..{C.WF_BLOCKS[bi - 1][0]}', **{k: w[i] / max(w.sum(), 1e-12) for i, k in enumerate(BASE)}})
    W = pd.DataFrame(wrows); W.to_csv(f'{C.RES}/stack_weights{TAG}.csv', index=False)

    # IC（每天 Spearman 相關的平均）
    ic_rows = []
    for k in BASE + ['LGB_ALL', 'EQ', 'STACK']:
        x = E.dropna(subset=[k])
        ic = x.groupby('date').apply(lambda g: g[k].corr(g.resid_r, method='spearman'))
        ic_rows.append({'method': k, **{str(y): v for y, v in ic.groupby(ic.index.year).mean().items()},
                        f'from_{C.TEST_START.date()}': ic[ic.index >= C.TEST_START].mean()})
    IC = pd.DataFrame(ic_rows)

    # AR：和 W0 相同的決策規則
    # beta 對沖會在 score 上加 c * beta（c 每格 0.0025），所以 score 的大小要和 production 的 p_e_c 同一個尺度，
    # 否則對沖不是沒作用（score 太小）就是太強。把每個方法的 score 縮放成：當天置中後的標準差 = LGB 機率置中後的標準差
    sd_ref = C.daily_center(E.LGB, E.date).std()
    print(f'score scale: sd of centred LGB probability = {sd_ref:.4f}')
    daily = {}
    for k in BASE + ['LGB_ALL', 'EQ', 'STACK']:
        col = 'r_' + k if k in BASE + ['LGB_ALL'] else k          # base model 用當天排名（已置中），合成本來就置中
        x = E.dropna(subset=[col])
        v = C.daily_center(x[col], x.date)
        sc = x[['date', 'stock_id']].assign(score=(v / v.std() * sd_ref).values)
        for lam in (0.5, 1.0):
            ar, _ = C.ar_from_score(sc, P, lam=lam)
            daily[f'{k} lam{lam}'] = ar
        print(f'AR {k} done ({time.time() - t0:.0f}s)')
    prod = pd.read_pickle(f'{C.ROOT}/v11/cache/v11f_daily.pkl')
    for name, key in (('W0 (production)', 'W0 (10/27 upload)'), ('v11', 'v11'), ('v9', 'v9')):
        s = prod[key]['AR']; s.index = pd.to_datetime(s.index); daily[name] = s
    D = pd.DataFrame(daily).sort_index()
    D.to_csv(f'{C.RES}/v17_daily{TAG}.csv')

    # 總表
    lines = []
    pr = lambda s='': lines.append(s)
    pd.set_option('display.width', 250)
    pr(f'v17 walk-forward, norm = {NORM}  ({pd.Timestamp.now():%Y-%m-%d %H:%M})')
    pr(f'selected features ({len(feats)}): {", ".join(feats)}')
    pr(f'L2-Boosting M = {M_BEST} (validation 2024 IC by M: ' + ', '.join(f'{m}:{v:.4f}' for m, v in ics.items()) + ')')
    pr('\n== IC（每天 Spearman(score, e) 的平均）')
    pr(IC.round(4).to_string(index=False))
    pr('\n== stacking 權重（NNLS，已正規化成總和 1）')
    pr(W.round(3).to_string(index=False))
    common_end = prod['W0 (10/27 upload)'].index.max()
    for title, a, b in C.REPORT:
        b = pd.Timestamp(common_end) if b == 'W0_END' else (D.index.max() if b == 'LAST' else b)
        S = D[(D.index >= a) & (D.index <= b)]
        rows = [C.summarize(S[c], c) for c in S.columns if S[c].notna().sum() > 0]
        pr(f'\n== AR（bp/日）{title}')
        pr(pd.DataFrame(rows).set_index('name').round(2).to_string())
        if 'W0 (production)' in S and S['W0 (production)'].notna().sum() > 0:
            pr('\n   和 W0 的差（每天相減再平均，t 用天數）：')
            for c in S.columns:
                if c.endswith('lam0.5'):
                    m, t, n = C.diff_t(S[c], S['W0 (production)'])
                    pr(f'   {c:<16} - W0 = {m:+6.2f} bp/日  t {t:+.2f}  ({n} 天)')
    txt = '\n'.join(lines)
    open(f'{C.RES}/v17_summary{TAG}.txt', 'w', encoding='utf-8').write(txt)
    print(txt)
    print(f'done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
