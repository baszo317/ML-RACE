r"""build_sel69.py -- M5 的 sel_69 = v17 選出的 59 個（sel_59）+ v22 的 10 個新 feature -> v22\cache\sel69.parquet
先跑 v17\build_features.py 和 feat22.py、feat22c.py。sets.json 的 s8k 是這 10 個的名稱和順序"""
import os, json, pickle
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    F59 = json.load(open(ROOT + '/v17/results/ext/selected_features.json', encoding='utf-8'))['features']; F10 = json.load(open(ROOT + '/v22/sets.json', encoding='utf-8'))['s8k']
    T = pd.read_parquet(ROOT + '/v17/cache/panel17.parquet', columns=['date', 'stock_id'] + F59); T['date'] = pd.to_datetime(T.date).astype('datetime64[ns]'); T['stock_id'] = T.stock_id.astype(str)
    A = {}
    for q in ('feat22', 'feat22c'):
        A.update(pickle.load(open(f'{ROOT}/v22/cache/{q}.pkl', 'rb')))
    for k in F10:                                                  # 日期 x 股票的表 -> 對到每一列
        z = A[k]; i, j = z.index.get_indexer(T.date), pd.Index([str(c) for c in z.columns]).get_indexer(T.stock_id)
        T[k] = np.where((i >= 0) & (j >= 0), z.to_numpy(np.float32)[i, j], np.nan).astype(np.float32)
    T.to_parquet(ROOT + '/v22/cache/sel69.parquet', index=False); print(T.shape)


if __name__ == '__main__':
    main()
