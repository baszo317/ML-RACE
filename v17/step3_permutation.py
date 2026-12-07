r"""
step3_permutation.py -- Stage 2：permutation importance + 逐日的顯著性檢定（permutation test），在 2024 驗證期上做。

  python step3_permutation.py
輸入 cache\panel17.parquet、results\stage1_selected.json。
輸出：
  results\stage2_perm.csv          每個 feature 打亂後驗證 loss 增加多少、t 值
  results\selected_features.json   最後留下的 feature（v17 之後所有模型都只用這些）

做法：
  1. 用 SEL_TRAIN（2020-03..2023-12）和 Stage 1 留下的 feature 訓練一個 Random Forest。
  2. 在 SEL_VAL（2024 全年，模型沒看過）算每個 row 的加權 log-loss。
  3. 一次只打亂一個 feature（把那一欄在驗證期的 row 之間隨機重排，其他欄不動），重算 log-loss。
     如果這個 feature 真的有用，打亂後模型變笨，loss 會變大；沒用的 feature 打亂後 loss 幾乎不變。
  4. 重複打亂 REPEATS 次取平均，得到每一天的 loss 增加量 d_t（每天 100 支的平均）。
  5. 檢定：H0「這個 feature 沒用」之下 d_t 的期望值 = 0。用 t = mean(d_t) / sd(d_t) * sqrt(天數)，
     把「一天」當一個觀測值（同一天 100 支股票的誤差彼此相關，不能當 100 個獨立樣本）。
  6. 留下 t > T_MIN 的 feature。
  7. 相關 feature 的問題：gap_bias_20 / 60 / 250 這種很像的 feature，只打亂其中一個時，模型還能從另外幾個拿到
     同樣的資訊，loss 幾乎不變 -> 每一個單獨看都「沒用」，但整組其實很有用。所以再做一次「群組打亂」：
     先把 |Spearman rho| > CLUSTER_RHO 的 feature 分成同一群（hierarchical clustering），整群一起打亂，
     群組 t > T_MIN 的話，留下那一群裡 Stage 1 importance 最高的一個當代表。
  最後留下的 = 單獨顯著的 feature ∪ 顯著群組的代表。
"""
import json, time
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
import common17 as C

REPEATS = 5
T_MIN = 2.0
CLUSTER_RHO = 0.7
RF_PARAMS = dict(n_estimators=300, min_samples_leaf=500, max_features='sqrt', max_samples=0.5, n_jobs=-1)


def main():
    t0 = time.time()
    P = C.labelled(C.load_panel())
    feats = json.load(open(f'{C.RES}/stage1_selected.json'))['features']
    T = C.period(P, *C.SEL_TRAIN); V = C.period(P, *C.SEL_VAL)
    med = T[feats].median()
    Xt = T[feats].fillna(med).values.astype(np.float32); Xv = V[feats].fillna(med).values.astype(np.float32)
    yt, yv = T.y_resid.values.astype(int), V.y_resid.values.astype(int)
    wt = C.sample_weight(T.resid_r.values)
    wv = np.minimum(np.abs(V.resid_r.values), 0.05); wv = wv / wv.mean()
    rf = RandomForestClassifier(random_state=C.SEED, **RF_PARAMS).fit(Xt, yt, sample_weight=wt)
    base = C.weighted_logloss_rows(yv, rf.predict_proba(Xv)[:, 1], wv)
    days = V.date.values
    base_day = pd.Series(base).groupby(days).mean()
    print(f'RF on {len(feats)} stage-1 features; val 2024 {len(V)} rows, {len(base_day)} days, '
          f'weighted log-loss {base.mean():.5f}  ({time.time() - t0:.0f}s)')
    rng = np.random.default_rng(C.SEED)

    def perm_test(cols):
        """把 cols 這幾欄一起打亂（同一個隨機排列，保留它們彼此的關係），回傳 (平均 loss 增加, t, 正的天數比例)"""
        inc = np.zeros(len(base_day)); keep = Xv[:, cols].copy()
        for r in range(REPEATS):
            Xv[:, cols] = keep[rng.permutation(len(keep))]
            l = C.weighted_logloss_rows(yv, rf.predict_proba(Xv)[:, 1], wv)
            inc += (pd.Series(l - base).groupby(days).mean()).values / REPEATS
        Xv[:, cols] = keep
        m, s = inc.mean(), inc.std(ddof=1)
        return m * 1e4, (m / s * np.sqrt(len(inc)) if s > 0 else 0.0), (inc > 0).mean()

    # (a) 一次打亂一個 feature
    rows = []
    for j, f in enumerate(feats):
        m, t, pos = perm_test([j])
        rows.append({'feature': f, 'loss_increase_x1e4': m, 't': t, 'share_days_positive': pos})
        if (j + 1) % 40 == 0:
            print(f'  single {j + 1}/{len(feats)}  ({time.time() - t0:.0f}s)')
    g = C.feature_groups(feats)
    R = pd.DataFrame(rows); R['group'] = R.feature.map(g)

    # (b) 群組打亂：|rho| > CLUSTER_RHO 的分成一群
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    rho = T[feats].rank().corr().abs().fillna(0).values.copy()
    np.fill_diagonal(rho, 1.0)
    Z = linkage(squareform(1 - rho, checks=False), method='average')
    cl = fcluster(Z, t=1 - CLUSTER_RHO, criterion='distance')
    R['cluster'] = cl
    s1 = pd.read_csv(f'{C.RES}/stage1_rf.csv').set_index('feature').importance
    R['stage1_importance'] = R.feature.map(s1)
    crow = []
    for k in sorted(set(cl)):
        idx = [j for j in range(len(feats)) if cl[j] == k]
        members = [feats[j] for j in idx]
        rep = max(members, key=lambda f: s1.get(f, 0))
        if len(idx) == 1:
            r1 = R.loc[R.feature == members[0]].iloc[0]
            m, t, pos = r1.loss_increase_x1e4, r1.t, r1.share_days_positive
        else:
            m, t, pos = perm_test(idx)
        crow.append({'cluster': k, 'size': len(idx), 'representative': rep, 'loss_increase_x1e4': m, 't': t,
                     'share_days_positive': pos, 'members': ' '.join(members)})
    G = pd.DataFrame(crow).sort_values('t', ascending=False).reset_index(drop=True)
    G.to_csv(f'{C.RES}/stage2_clusters.csv', index=False)
    print(f'{len(G)} clusters (|rho| > {CLUSTER_RHO})  ({time.time() - t0:.0f}s)')

    R['selected_single'] = R.t > T_MIN
    reps = set(G.loc[G.t > T_MIN, 'representative'])
    R['selected_cluster_rep'] = R.feature.isin(reps)
    R['selected'] = R.selected_single | R.selected_cluster_rep
    R = R.sort_values('t', ascending=False).reset_index(drop=True)
    R.to_csv(f'{C.RES}/stage2_perm.csv', index=False)
    sel = R[R.selected].sort_values('stage1_importance', ascending=False).feature.tolist()
    json.dump({'features': sel, 'n_stage1': len(feats), 'n_selected': len(sel), 't_min': T_MIN, 'repeats': REPEATS,
               'cluster_rho': CLUSTER_RHO, 'n_single': int(R.selected_single.sum()), 'n_cluster_reps': len(reps)},
              open(f'{C.RES}/selected_features.json', 'w'), indent=1)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 90)
    print(R.head(30).round(3).to_string())
    print(G.head(25).round(3).to_string())
    print(f'\nsingle significant {int(R.selected_single.sum())}, significant clusters {len(reps)}, '
          f'selected {len(sel)} / {len(feats)} (t > {T_MIN})')
    print(R[R.selected].group.value_counts().to_string())
    print(f'done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
