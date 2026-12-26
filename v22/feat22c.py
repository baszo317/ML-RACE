r"""feat22c.py -- 「相似的日子」3 個 feature：sim、sim_us、sim_tw（sel_69 都有用）。build(cut) 的規則和 feat22.py 一樣"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, ROOT + '/v22')
import numpy as np, pandas as pd, raw22 as W
from v22sim import standard, predict, blocks

NAMES = ['sim', 'sim_us', 'sim_tw']
SET = dict(sim=['us', 'asia_open', 'asia_prev', 'tw_intra', 'tw_night', 'basis', 'foreign'], sim_us=['us', 'asia_open'], sim_tw=['tw_intra', 'foreign'])


def build(cut=None):
    if cut is not None:
        cut = pd.Timestamp(cut)
    R = W.load(cut, need=('inst', 'ssf')); cal = R['cal']
    cal = cal.append(pd.DatetimeIndex([cut if cut is not None else cal[-1] + pd.Timedelta(days=1)]))
    R = {k: (cal if k == 'cal' else v.reindex(cal)) for k, v in R.items()}
    B, Y = blocks(R, cut)
    Z = {k: standard(v) for k, v in B.items()}
    return {n: predict([Z[k] for k in L], Y['clip'], 1000).astype(np.float32) for n, L in SET.items()}


if __name__ == '__main__':
    import time, pickle
    t = time.time(); F = build(); os.makedirs(ROOT + '/v22/cache', exist_ok=True)
    pickle.dump(F, open(ROOT + '/v22/cache/feat22c.pkl', 'wb'))
    print(f'{time.time() - t:.0f}s', {k: v.shape for k, v in F.items()})
