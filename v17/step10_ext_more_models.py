r"""
step10_ext_more_models.py -- 在 ext 版本（59 個 feature）加入 MLP、kNN、深層 LightGBM 當 base model，重做 NNLS stacking，
用 race ver 的標準（Top25 + 除權息，D / V）和 ext G、race C.LU 比較。

  set V17_VARIANT=ext & python step10_ext_more_models.py      （run_v17.bat extmore）
需要 cache\panel17_ext.parquet、cache\oof17_ext.parquet、results\ext\selected_features.json。
輸出：
  cache\oof17_ext_more.parquet         三個新 base model 的樣本外預測（walk-forward，每年只用那年以前的資料訓練）
  results\ext\ext_more_eval.txt        總表
  results\ext\ext_more_daily.csv       每個方法每天的 AR（race 標準）
  results\ext\ext_more_weights.csv     每一年的 NNLS 權重

新的 base model（參數和 step5 完全相同，事先固定，沒有在這裡調）：
  MLP       小型神經網路（32-16，early stopping）
  KNN       k-nearest neighbours（k = 500，feature 截尾 + 標準化）
  LGB_DEEP  LightGBM，葉子 63、每片葉子至少 200 個樣本
注意：這三個模型是「看過 step5 的結果（它們在 12 模型 NNLS 拿到權重）」之後才挑進來的，所以 V 期的比較有 selection bias，
見 README 4.11。
"""
import os, json, time, warnings
os.environ['V17_VARIANT'] = 'ext'
import numpy as np, pandas as pd
from scipy.optimize import nnls
import common17 as C
import step4_walkforward as S4
from step5_more_models import prep
from step7_race_std_eval import decide_sd, nw_t, D_RANGE, V_RANGE, RACE

warnings.filterwarnings('ignore')
BASE4 = ['LR', 'RF', 'LGB', 'L2B']
NEW3 = ['MLP', 'KNN', 'LGB_DEEP']


def fit_new3(T, feats):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    import lightgbm as lgb
    y = T.y_resid.astype(int).values; w = C.sample_weight(T.resid_r.values)
    f = prep(T, feats); X = f(T)
    out = {}
    mlp = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, batch_size=1024, learning_rate_init=1e-3, max_iter=50,
                        early_stopping=True, validation_fraction=0.1, n_iter_no_change=3, random_state=C.SEED)
    try:
        mlp.fit(X, y, sample_weight=w)
    except TypeError:
        mlp.fit(X, y)
    out['MLP'] = lambda D: mlp.predict_proba(f(D))[:, 1]
    knn = KNeighborsClassifier(n_neighbors=500, n_jobs=-1).fit(X, y)
    out['KNN'] = lambda D: knn.predict_proba(f(D))[:, 1]
    prm = dict(S4.LGB_PRM, num_leaves=63, min_data_in_leaf=200)
    dd = np.sort(T.date.unique()); cut = dd[-120]
    ds = lambda D: lgb.Dataset(D[feats].values, D.y_resid.astype(int).values, weight=C.sample_weight(D.resid_r.values))
    m = lgb.train(prm, ds(T[T.date < cut]), 1000, valid_sets=[ds(T[T.date >= cut])], callbacks=[lgb.early_stopping(100, verbose=False)])
    m = lgb.train(prm, ds(T), max(m.best_iteration, 20))
    out['LGB_DEEP'] = lambda D: m.predict(D[feats].values)
    return out


def main():
    t0 = time.time()
    P = C.load_panel(); L = C.labelled(P)
    feats = json.load(open(f'{C.RES}/selected_features.json'))['features']
    f_oof = f'{C.CACHE}/oof17_ext_more.parquet'
    if os.path.exists(f_oof) and os.environ.get('V17_REFIT') != '1':
        O3 = pd.read_parquet(f_oof); print(f'using {f_oof}')
    else:
        parts = []
        for bi, (Y, b0, b1) in enumerate(C.WF_BLOCKS):
            tr = L[(L.date >= C.TRAIN_START) & (L.date < b0)]
            te = L[(L.date >= b0) & (L.date <= b1)]
            out = te[['date', 'stock_id']].copy()
            for k, fn in fit_new3(tr, feats).items():
                out[k] = fn(te)
            parts.append(out)
            print(f'{Y}: {len(tr)} train rows, {len(te)} test rows  ({time.time() - t0:.0f}s)')
        O3 = pd.concat(parts, ignore_index=True); O3.to_parquet(f_oof, index=False)
    O3['date'] = pd.to_datetime(O3.date).astype('datetime64[ns]'); O3['stock_id'] = O3.stock_id.astype(str)
    O4 = pd.read_parquet(f'{C.CACHE}/oof17_ext.parquet')
    O4['date'] = pd.to_datetime(O4.date).astype('datetime64[ns]'); O4['stock_id'] = O4.stock_id.astype(str)
    E = O4.merge(O3, on=['date', 'stock_id']).merge(L[['date', 'stock_id', 'resid_r']], on=['date', 'stock_id'], how='left')
    ALL = BASE4 + NEW3
    for k in ALL:
        E['r_' + k] = E.groupby('date')[k].rank(pct=True) - 0.5
    u = E.resid_r.clip(-0.05, 0.05).values
    sets = {'G (ext, 4 個)': BASE4, 'NNLS 7 個 (4 + MLP, KNN, LGB_DEEP)': ALL, 'NNLS LR + LGB + 3 個': ['LR', 'LGB'] + NEW3}
    wrows, scores = [], {}
    for name, ms in sets.items():
        cols = ['r_' + k for k in ms]; s = pd.Series(np.nan, index=E.index)
        for b in sorted(E.block.unique())[1:]:
            m = (E.block < b).values
            w, _ = nnls(E.loc[m, cols].values, u[m])
            s[(E.block == b).values] = E.loc[E.block == b, cols].values @ w
            wrows.append({'stack': name, 'year': C.WF_BLOCKS[b][0], **{k: w[i] / max(w.sum(), 1e-12) for i, k in enumerate(ms)}})
        scores[name] = s
    E['EQ7'] = E[['r_' + k for k in ALL]].mean(axis=1); scores['EQ 7 個（平均排名）'] = E['EQ7']
    for k in ALL:
        scores[k] = E[k]
    W = pd.DataFrame(wrows); W.to_csv(f'{C.RES}/ext_more_weights.csv', index=False)

    INFO = P.loc[P.top50.astype(bool), ['date', 'stock_id', 'target_r'] + list(C.EX4)].set_index(['date', 'stock_id']).sort_index()
    idx = pd.MultiIndex.from_frame(E[['date', 'stock_id']])
    D = pd.DataFrame({k: decide_sd(pd.Series(np.asarray(s), index=idx).dropna(), INFO) for k, s in scores.items()})
    for f, two in (('stage1_D_daily.csv', False), ('stage2_V_daily.csv', True)):
        R = pd.read_csv(os.path.join(RACE, f), header=[0, 1] if two else 0, index_col=0)
        R = R[R.index.astype(str).str.match(r'\d{4}-\d{2}-\d{2}')]; R.index = pd.to_datetime(R.index)
        key = ('C.LU', 'AR') if two else 'C.LU'
        if key in R.columns:
            s = R[key].astype(float)
            D['race C.LU'] = D['race C.LU'].combine_first(s) if 'race C.LU' in D else s
    D = D.sort_index(); D.to_csv(f'{C.RES}/ext_more_daily.csv')

    G = 'G (ext, 4 個)'
    lines = [f'v17 ext + MLP / KNN / LGB_DEEP, race_std standard (Top25 + ex-dividend, no hedge, NW t 5 lags), bp/day  '
             f'({pd.Timestamp.now():%Y-%m-%d %H:%M})', '']
    for title, (a, b) in (('V = 2025-01-02 .. 2026-11-09', V_RANGE), ('D = 2022-01-03 .. 2024-12-31（stacking 從 2023 起才有）', D_RANGE)):
        S = D[(D.index >= a) & (D.index <= b)]
        rows = []
        for c in S.columns:
            x = S[c].dropna()
            if not len(x):
                continue
            r = {'method': c, 'days': len(x), 'AR': x.mean(), 'NW t': nw_t(x.values)}
            for y, g in x.groupby(x.index.year):
                r[str(y)] = g.mean()
            for ref, lab in ((G, 'G'), ('race C.LU', 'C.LU')):
                if c != ref and ref in S:
                    d = (S[c] - S[ref]).dropna(); r[f'-{lab}'] = d.mean(); r[f't_{lab}'] = nw_t(d.values)
            rows.append(r)
        lines += [f'== {title}', pd.DataFrame(rows).set_index('method').round(2).to_string(), '']
    lines += ['== NNLS 權重（正規化成總和 1；每年用之前年份的樣本外預測學）', W.round(3).to_string(index=False)]
    # 每個 base model 的 IC
    ic = {k: E.dropna(subset=[k]).groupby('date').apply(lambda g: g[k].corr(g.resid_r, method='spearman')) for k in ALL}
    lines += ['', '== IC（每天 Spearman，平均）', pd.DataFrame({k: v.groupby(v.index.year).mean() for k, v in ic.items()}).round(4).to_string()]
    cr = E[['r_' + k for k in ALL]].corr().round(2); cr.index = cr.columns = ALL
    lines += ['', '== base model 排名的相關係數', cr.to_string()]
    txt = '\n'.join(lines)
    open(f'{C.RES}/ext_more_eval.txt', 'w', encoding='utf-8').write(txt)
    print(txt); print(f'done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
