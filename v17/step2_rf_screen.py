r"""
step2_rf_screen.py -- Stage 1：用 Random Forest 的 feature importance 初篩，並用「影子 feature」當及格線。

  python step2_rf_screen.py
輸入 cache\panel17.parquet；只用 SEL_TRAIN（2020-03 .. 2023-12），不碰 2024 以後。
輸出：
  results\stage1_rf.csv           每個 feature 的 importance、影子及格線、過了幾輪
  results\stage1_selected.json    通過 Stage 1 的 feature

做法：
  1. label = 這支股票今天贏過 100 支平均嗎（y_resid），樣本權重 = min(|e|, 5%)。
  2. 每個 feature 複製一份並把那一欄隨機打亂 = 影子 feature（shadow）。影子和原本的分佈一模一樣，
     但和 label 一點關係都沒有，所以它拿到的 importance 就是「純靠運氣」能拿到的 importance。
  3. 真 feature + 影子一起丟進 Random Forest，算 impurity importance（MDI）。
  4. 一個 feature 的 importance 要贏過影子 importance 的第 95 百分位，才算這一輪及格。
  5. 換不同的打亂方式重複 3 輪，至少 2 輪及格才留下（類似 Boruta）。
  6. 去重複：留下的 feature 裡，兩兩 Spearman 相關 |rho| > 0.95 的，只留 importance 高的那個。
"""
import json, time
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
import common17 as C

ROUNDS = 3
RF_PARAMS = dict(n_estimators=300, min_samples_leaf=500, max_features='sqrt', max_samples=0.5, n_jobs=-1)
REDUNDANT_RHO = 0.95


def main():
    t0 = time.time()
    P = C.labelled(C.load_panel())
    feats = C.all_features(P)
    T = C.period(P, *C.SEL_TRAIN)
    X = T[feats]
    med = X.median()
    X = X.fillna(med).values.astype(np.float32)
    y = T.y_resid.values.astype(int); w = C.sample_weight(T.resid_r.values)
    print(f'SEL_TRAIN {T.date.min().date()}..{T.date.max().date()}: {len(T)} rows, {len(feats)} features')
    rng = np.random.default_rng(C.SEED)
    imp = np.zeros((ROUNDS, len(feats))); thr = np.zeros(ROUNDS); hits = np.zeros(len(feats), int)
    for r in range(ROUNDS):
        S = np.empty_like(X)
        for j in range(X.shape[1]):
            S[:, j] = X[rng.permutation(len(X)), j]                    # 影子：同一欄打亂
        rf = RandomForestClassifier(random_state=C.SEED + r, **RF_PARAMS)
        rf.fit(np.hstack([X, S]), y, sample_weight=w)
        fi = rf.feature_importances_
        real, shadow = fi[:len(feats)], fi[len(feats):]
        imp[r] = real; thr[r] = np.quantile(shadow, 0.95)
        hits += real > thr[r]
        print(f'round {r + 1}: shadow 95% = {thr[r]:.5f}, shadow max = {shadow.max():.5f}, '
              f'{(real > thr[r]).sum()} features pass  ({time.time() - t0:.0f}s)')
    g = C.feature_groups(feats)
    R = pd.DataFrame({'feature': feats, 'group': [g[f] for f in feats], 'importance': imp.mean(0),
                      'shadow_q95': thr.mean(), 'rounds_passed': hits})
    R['ratio_to_shadow'] = R.importance / R.shadow_q95
    R['pass_rf'] = R.rounds_passed >= 2
    R = R.sort_values('importance', ascending=False).reset_index(drop=True)

    # 去重複：照 importance 由高到低，和已經留下的任何一個 |rho| > 0.95 就丟掉
    keep, dropped_for = [], {}
    cand = R[R.pass_rf].feature.tolist()
    rho = T[cand].rank().corr().abs() if cand else pd.DataFrame()
    for f in cand:
        hit = [k for k in keep if rho.loc[f, k] > REDUNDANT_RHO]
        if hit:
            dropped_for[f] = hit[0]
        else:
            keep.append(f)
    R['redundant_with'] = R.feature.map(dropped_for)
    R['selected_stage1'] = R.feature.isin(keep)
    R.to_csv(f'{C.RES}/stage1_rf.csv', index=False)
    json.dump({'features': keep, 'n_input': len(feats), 'n_pass_rf': int(R.pass_rf.sum()), 'n_selected': len(keep)},
              open(f'{C.RES}/stage1_selected.json', 'w'), indent=1)
    print(R.head(40).round(5).to_string())
    print(f'\npass RF {int(R.pass_rf.sum())} / {len(feats)}, after removing |rho| > {REDUNDANT_RHO}: {len(keep)}')
    print(R[R.selected_stage1].group.value_counts().to_string())
    print(f'done ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
