r"""
common17.py -- 共用設定：路徑、feature selection 用的期間、feature 分組、樣本權重。

候選 feature 來自這些程式（只 import）：
  * transformer\comp_features.py   B 組 67 個（只用競賽資料）
  * v5\features_extra.py           XR 30 個（B 組的當天排名）、日曆 cal_* 7 個、mkt_intra_20 / mkt_absr_20、除權息旗標
  * v9\features_v3.py              NEW 5 個、XRN 5 個
  * v9\rolling9.py                 NIGHT 2 個（台指期夜盤）、SIG 2 個（最近的波動大小）
  * v10\alpha158.py                Alpha158 158 個
  * race ver\race_std\research\build_panel.py   C 組 169 個（= M2 用的 v5re_169）
  * step6_combo_features.py、step8_ext_features.py   把相關的 feature 加減乘除（cx_、kx_）和它們的當天排名
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'data')
CACHE = os.path.join(HERE, 'cache'); RES = os.path.join(HERE, 'results', 'ext')
for _d in (CACHE, RES):
    os.makedirs(_d, exist_ok=True)
for _p in (os.path.join(ROOT, 'v5'), os.path.join(ROOT, 'transformer'), os.path.join(ROOT, 'v9'), os.path.join(ROOT, 'v10')):
    if _p not in sys.path:
        sys.path.append(_p)

PANEL = os.path.join(CACHE, 'panel17.parquet')                 # build_features.py 的輸出

# ------------------------------------------------------------------ feature selection 用的期間（事先固定）
TRAIN_START = pd.Timestamp('2020-03-02')
SEL_TRAIN = (TRAIN_START, pd.Timestamp('2023-12-31'))     # feature selection 用的訓練期
SEL_VAL = (pd.Timestamp('2024-01-01'), pd.Timestamp('2024-12-31'))   # feature selection 用的驗證期

# ------------------------------------------------------------------ 不是 feature 的欄位
ID_COLS = ['date', 'stock_id']
NOT_FEATURE = {'date', 'stock_id', 'top50', 'core', 'y', 'target_r', 'resid_r', 'y_resid', 'ex_today', 'ex_next1', 'ex_prev1',
               'ex_prev2', 'is_pred',
               'mkt_r',          # 當天 100 支的平均報酬 = 當天的答案，絕對不能當 feature
               'has_label', 'stale_us'}   # 程式內部用的旗標
EX4 = ('ex_today', 'ex_next1', 'ex_prev1', 'ex_prev2')

# 隨機種子固定，結果可以重現
SEED = 17

# C 組裡用外部公開資料算的 40 個（build_panel.py 的 K_STOCK + K_DAY）
C_CRAWLED = {'adr_ret_1', 'adr_prem', 'adr_prem_chg_1', 'adr_prem_z20', 'sector_ret_1', 'sector_ret_5', 'sector_rel_1',
             'margin_chg_vol', 'margin_util', 'margin_chg5', 'short_chg_vol', 'short_margin_ratio', 'short_chg5', 'offset_vol',
             'sbl_sell_vol', 'sbl_bal_v20', 'sbl_chg_vol', 'sbl_chg5_v20', 'daytrade_ratio', 'daytrade_ratio_rel20', 'daytrade_imb',
             'rank_margin_chg_vol', 'rank_sbl_sell_vol', 'rank_daytrade_ratio',
             'n225_gap', 'ks11_gap', 'asia_gap_mean', 'sox_ret_1', 'sox_ret_5', 'sox_rel_ixic_1', 'tsm_ret_1', 'K_adr_prem',
             'K_adr_prem_chg_1', 'K_adr_prem_z20', 'twd_ret_1', 'twd_ret_5', 'tnx_chg_1', 'tnx_chg_5', 'dxy_ret_1', 'dxy_ret_5'}


def feature_groups(cols):
    """每個 feature 屬於哪一組（只用來寫報告）"""
    import features_extra as fe
    from features_v3 import NEW, XRN
    B = json.load(open(os.path.join(ROOT, 'transformer', 'final_feature_lists.json')))['B_competition_only']
    g = {}
    for c in cols:
        if c.startswith('a158_'):
            g[c] = 'Alpha158'
        elif c in B:
            g[c] = 'B'
        elif c in fe.XR:
            g[c] = 'XR'
        elif c in NEW:
            g[c] = 'NEW'
        elif c in XRN:
            g[c] = 'XRN'
        elif c in fe.CAL:
            g[c] = 'CAL'
        elif c in fe.MKT_EXTRA:
            g[c] = 'MKT_EXTRA'
        elif c in ('night_ret', 'night_range'):
            g[c] = 'NIGHT'
        elif c in ('absr_60', 'absres_60'):
            g[c] = 'SIG'
        elif c.startswith('cx_') or c.startswith('xr_cx_'):
            g[c] = 'COMBO'
        elif c.startswith('kx_') or c.startswith('xr_kx_'):
            g[c] = 'EXT_COMBO'
        elif c.startswith('C__'):
            g[c] = 'C_CRAWLED' if c[3:] in C_CRAWLED else 'C'
        else:
            g[c] = 'other'
    return g


def load_panel():
    P = pd.read_parquet(PANEL)
    P['date'] = pd.to_datetime(P.date).astype('datetime64[ns]'); P['stock_id'] = P.stock_id.astype(str)
    return P


def all_features(P):
    return [c for c in P.columns if c not in NOT_FEATURE and P[c].dtype.kind in 'fiub']


def labelled(P):
    return P[P.target_r.notna() & P.resid_r.notna()]


def sample_weight(e):
    """樣本權重 = min(|e|, 5%)，再除以平均。和 AR 分數一致：報酬越大的 row，猜對猜錯影響越大"""
    w = np.minimum(np.abs(e), 0.05)
    return w / w.mean()


def period(P, a, b):
    return P[(P.date >= a) & (P.date <= b)]


def weighted_logloss_rows(y, p, w):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -w * (y * np.log(p) + (1 - y) * np.log(1 - p))
