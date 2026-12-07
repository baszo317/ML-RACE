r"""
step5_more_models.py -- 多加幾個 base model，並讓 stacking 的權重可以是負的（負 = 把那個模型的預測反過來用）。

  python step5_more_models.py
需要 step4 的 cache\oof17.parquet（LR、RF、LGB、L2B 直接沿用，不重訓）。
輸出：
  cache\oof17_more.parquet        新 base model 的樣本外預測
  results\v17_more_daily.csv      每個方法每天的 AR
  results\v17_more_summary.txt    總表
  results\v17_more_weights.csv    每一年、每種 stacking 的權重

新的 base model（一樣只用 24 個 feature，walk-forward 每年重訓，只用那年以前的資料）：
  ET         ExtraTrees（切點隨機，比 RF 更平滑）
  KNN        k-nearest neighbours（k = 500，feature 先標準化，找最像的 500 個歷史 row，看它們有幾成贏過平均）
  NB         Gaussian Naive Bayes（假設 feature 彼此獨立的機率模型）
  MLP        小型神經網路（32-16，early stopping）
  SVM        linear SVM（hinge loss；輸出是到分隔平面的距離）
  RIDGE      ridge regression 直接預測 e（截在 ±5%），不是分類
  LGB_DEEP   LightGBM，葉子 63、每片葉子至少 200 個樣本（比較複雜）
  LGB_SHALLOW LightGBM，葉子 4（接近一堆小規則相加）
stacking（每一種都用 2022 到 Y−1 年的樣本外預測學權重，再預測 Y 年；輸入都是當天排名）：
  NNLS       權重 >= 0（原本的 G）
  OLS        不限制正負（負權重 = 反向使用那個模型）
  RIDGE_ST   不限制正負，但加 L2 懲罰讓權重不要太極端；懲罰大小用「留一年」交叉驗證在學權重的年份裡選
兩組 base model：BASE4（原本 4 個）、ALL12（4 + 8 個）。
"""
import json, time, warnings
import numpy as np, pandas as pd
from scipy.optimize import nnls
import common17 as C
import step4_walkforward as S4

warnings.filterwarnings('ignore')
BASE4 = ['LR', 'RF', 'LGB', 'L2B']
NEW = ['ET', 'KNN', 'NB', 'MLP', 'SVM', 'RIDGE', 'LGB_DEEP', 'LGB_SHALLOW']
ALPHAS = [0.0, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5]


def prep(T, feats):
    """訓練期截尾 + z-score（只用訓練期統計量），給需要標準化的模型用"""
    lo, hi = T[feats].quantile(0.01), T[feats].quantile(0.99)
    Z = T[feats].clip(lo, hi, axis=1); mu, sd = Z.mean(), Z.std().replace(0, 1)
    return lambda D: ((D[feats].clip(lo, hi, axis=1) - mu) / sd).fillna(0).values.astype(np.float32)


def fit_new(T, feats):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import LinearSVC
    from sklearn.linear_model import Ridge
    import lightgbm as lgb
    y = T.y_resid.astype(int).values; w = C.sample_weight(T.resid_r.values)
    f = prep(T, feats); X = f(T)
    med = T[feats].median(); Xr = T[feats].fillna(med).values.astype(np.float32)
    out = {}
    et = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=500, max_features='sqrt', max_samples=0.5, bootstrap=True,
                              n_jobs=-1, random_state=C.SEED).fit(Xr, y, sample_weight=w)
    out['ET'] = lambda D: et.predict_proba(D[feats].fillna(med).values.astype(np.float32))[:, 1]
    knn = KNeighborsClassifier(n_neighbors=500, n_jobs=-1).fit(X, y)          # kNN 不吃樣本權重
    out['KNN'] = lambda D: knn.predict_proba(f(D))[:, 1]
    nb = GaussianNB().fit(X, y, sample_weight=w)
    out['NB'] = lambda D: nb.predict_proba(f(D))[:, 1]
    mlp = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, batch_size=1024, learning_rate_init=1e-3, max_iter=50,
                        early_stopping=True, validation_fraction=0.1, n_iter_no_change=3, random_state=C.SEED)
    try:
        mlp.fit(X, y, sample_weight=w)
    except TypeError:                                                         # 舊版 sklearn 沒有 sample_weight
        mlp.fit(X, y)
    out['MLP'] = lambda D: mlp.predict_proba(f(D))[:, 1]
    svm = LinearSVC(C=0.01, max_iter=5000).fit(X, y, sample_weight=w)
    out['SVM'] = lambda D: svm.decision_function(f(D))
    rg = Ridge(alpha=1000.0).fit(X, T.resid_r.clip(-0.05, 0.05).values)
    out['RIDGE'] = lambda D: rg.predict(f(D))
    for name, extra in (('LGB_DEEP', dict(num_leaves=63, min_data_in_leaf=200)), ('LGB_SHALLOW', dict(num_leaves=4))):
        prm = dict(S4.LGB_PRM, **extra)
        dd = np.sort(T.date.unique()); cut = dd[-120]
        ds = lambda D: lgb.Dataset(D[feats].values, D.y_resid.astype(int).values, weight=C.sample_weight(D.resid_r.values))
        m = lgb.train(prm, ds(T[T.date < cut]), 1000, valid_sets=[ds(T[T.date >= cut])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        m = lgb.train(prm, ds(T), max(m.best_iteration, 20))
        out[name] = (lambda mm: (lambda D: mm.predict(D[feats].values)))(m)
    return out


def fit_stack(A, u, kind, years=None):
    if kind == 'NNLS':
        return nnls(A, u)[0], None
    if kind == 'OLS':
        return np.linalg.lstsq(A, u, rcond=None)[0], None
    # RIDGE_ST：留一年交叉驗證選懲罰
    def ridge(A_, u_, a):
        return np.linalg.solve(A_.T @ A_ + a * np.eye(A_.shape[1]), A_.T @ u_)
    uy = np.unique(years)
    if len(uy) < 2:
        a_best = 1000.0
    else:
        err = {}
        for a in ALPHAS:
            e = 0.0
            for y in uy:
                m = years == y
                w = ridge(A[~m], u[~m], a)
                e += -np.corrcoef(A[m] @ w, u[m])[0, 1] if np.std(A[m] @ w) > 0 else 0   # 以相關係數評估
            err[a] = e
        a_best = min(err, key=err.get)
    return ridge(A, u, a_best), a_best


def main():
    t0 = time.time()
    P = C.load_panel(); L = C.labelled(P)
    feats = json.load(open(f'{C.RES}/selected_features.json'))['features']
    O4 = pd.read_parquet(f'{C.CACHE}/oof17.parquet')
    O4['date'] = pd.to_datetime(O4.date).astype('datetime64[ns]'); O4['stock_id'] = O4.stock_id.astype(str)
    oof = []
    for Y in C.WF_YEARS:
        tr = L[L.date < pd.Timestamp(f'{Y}-01-01')]
        te = L[(L.date >= pd.Timestamp(f'{Y}-01-01')) & (L.date <= pd.Timestamp(f'{Y}-12-31'))]
        out = te[['date', 'stock_id']].copy()
        for k, fn in fit_new(tr, feats).items():
            out[k] = fn(te)
        oof.append(out)
        print(f'{Y}: {len(tr)} train rows, {len(te)} test rows  ({time.time() - t0:.0f}s)')
    O = pd.concat(oof, ignore_index=True)
    O.to_parquet(f'{C.CACHE}/oof17_more.parquet', index=False)
    E = O4.merge(O, on=['date', 'stock_id']).merge(L[['date', 'stock_id', 'resid_r']], on=['date', 'stock_id'], how='left')
    ALL = BASE4 + NEW
    for k in ALL:
        E['r_' + k] = E.groupby('date')[k].rank(pct=True) - 0.5
    u_all = E.resid_r.clip(-0.05, 0.05).values
    yr = E.date.dt.year.values

    wrows = []
    combos = {}
    for setname, ms in (('BASE4', BASE4), ('ALL12', ALL)):
        cols = ['r_' + k for k in ms]
        E[f'EQ_{setname}'] = E[cols].mean(axis=1); combos[f'EQ_{setname}'] = None
        for kind in ('NNLS', 'OLS', 'RIDGE_ST'):
            name = f'{kind}_{setname}'; E[name] = np.nan; combos[name] = None
            for Y in C.WF_YEARS[1:]:
                m = yr < Y
                w, a = fit_stack(E.loc[m, cols].values, u_all[m], kind, yr[m])
                E.loc[yr == Y, name] = E.loc[yr == Y, cols].values @ w
                wrows.append({'stack': name, 'year': Y, 'alpha': a, **{k: w[i] * 1e4 for i, k in enumerate(ms)}})
    W = pd.DataFrame(wrows); W.to_csv(f'{C.RES}/v17_more_weights.csv', index=False)

    # IC 和 AR（score 縮放方式和 step4 相同）
    sd_ref = C.daily_center(E.LGB, E.date).std()
    methods = ['r_' + k for k in ALL] + list(combos)
    daily, ic_rows = {}, []
    for col in methods:
        x = E.dropna(subset=[col])
        ic = x.groupby('date').apply(lambda g: g[col].corr(g.resid_r, method='spearman'))
        nm = col[2:] if col.startswith('r_') else col
        ic_rows.append({'method': nm, 'IC_2022_24': ic[ic.index < C.TEST_START].mean(), 'IC_test': ic[ic.index >= C.TEST_START].mean()})
        v = C.daily_center(x[col], x.date)
        ar, _ = C.ar_from_score(x[['date', 'stock_id']].assign(score=(v / v.std() * sd_ref).values), P, lam=0.5)
        daily[nm] = ar
    print(f'AR done ({time.time() - t0:.0f}s)')
    prod = pd.read_pickle(f'{C.ROOT}/v11/cache/v11f_daily.pkl')
    s = prod['W0 (10/27 upload)']['AR']; s.index = pd.to_datetime(s.index); daily['W0 (production)'] = s
    D = pd.DataFrame(daily).sort_index(); D.to_csv(f'{C.RES}/v17_more_daily.csv')

    end = pd.Timestamp(s.index.max())
    S = D[(D.index >= C.TEST_START) & (D.index <= end)]
    IC = pd.DataFrame(ic_rows).set_index('method')
    rows = []
    for c in S.columns:
        r = {'method': c, 'AR': S[c].mean(), 'sd': S[c].std()}
        for y, g in S[c].groupby(S.index.year):
            r[str(y)] = g.mean()
        if c != 'W0 (production)':
            r['-W0'], r['t_W0'], _ = C.diff_t(S[c], S['W0 (production)'])
            r['-G'], r['t_G'], _ = C.diff_t(S[c], S['NNLS_BASE4'])
            r['IC_test'] = IC.loc[c, 'IC_test']; r['IC_2022_24'] = IC.loc[c, 'IC_2022_24']
        rows.append(r)
    T = pd.DataFrame(rows).set_index('method')
    pd.set_option('display.width', 250)
    lines = [f'v17 step5: more base models + stacking with negative weights  ({pd.Timestamp.now():%Y-%m-%d %H:%M})',
             f'test 2025-01-01 .. {end.date()} ({len(S)} days), lambda 0.5, bp/day; G = NNLS_BASE4 (original)', '',
             T.round(3).to_string(), '', '== stacking weights (x1e4, per unit of daily rank; negative = model used in reverse)',
             W.round(2).to_string(index=False)]
    txt = '\n'.join(lines)
    open(f'{C.RES}/v17_more_summary.txt', 'w', encoding='utf-8').write(txt)
    print(txt)
    print(f'done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
