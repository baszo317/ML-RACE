r"""
step1_build_features.py -- 把以前所有版本試過的 feature 放進同一張表（每個 (日期, 股票) 一個 row）。

  python step1_build_features.py
輸出：
  cache\panel17.parquet          全部 feature + label
  results\feature_catalog.csv    每個 feature 的組別、缺值比例

時間規則（沿用以前的程式）：row D 的 feature 只用 D 日 09:00 前拿得到的資料。
"""
import time
import numpy as np, pandas as pd
import common17 as C


def main():
    t0 = time.time()
    import rolling9 as R9                     # v9：B + XR + CAL + MKT_EXTRA + 除權息 + NEW + XRN + NIGHT + SIG
    from alpha158 import add_alpha158          # v10：Alpha158
    P = R9.build_core(C.DATA)
    print(f'core panel: {P.shape}  ({time.time() - t0:.0f}s)')
    P = add_alpha158(P, C.DATA)
    print(f'+ Alpha158: {P.shape}  ({time.time() - t0:.0f}s)')
    P = P[P.date >= C.TRAIN_START].reset_index(drop=True)
    feats = C.all_features(P)
    P[feats] = P[feats].astype('float32')
    P.to_parquet(C.PANEL, index=False)
    g = C.feature_groups(feats)
    L = C.labelled(P)
    cat = pd.DataFrame({'feature': feats, 'group': [g[f] for f in feats],
                        'missing_share': [L[f].isna().mean() for f in feats],
                        'n_unique_per_day': [L.groupby('date')[f].nunique().median() for f in feats]})
    cat['day_constant'] = cat.n_unique_per_day <= 1          # 同一天 100 支都一樣（大盤、美股、日曆、夜盤）
    cat.to_csv(f'{C.RES}/feature_catalog.csv', index=False)
    print(cat.group.value_counts().to_string())
    print(f'{len(feats)} features, {L.date.nunique()} labelled days {L.date.min().date()}..{L.date.max().date()}, '
          f'{len(L)} rows; wrote {C.PANEL}  ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main()
