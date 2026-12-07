r"""
common17.py -- v17 共用設定：路徑、時間切分、feature 清單、評分函式。

v17 是「從零開始」的實驗版本，只做研究，不會改到 v9 / v11 / W0 每天跑的程式。
feature 的計算直接沿用以前版本的程式（只 import，不修改）：
  * transformer\comp_features.py   B 組 67 個
  * v5\features_extra.py           XR 30 個、日曆 cal_* 7 個、mkt_intra_20 / mkt_absr_20、除權息旗標、殘差 label
  * v9\features_v3.py              NEW 5 個、XRN 5 個
  * v9\rolling9.py                 NIGHT 2 個（台指期夜盤）、SIG 2 個
  * v10\alpha158.py                Alpha158 158 個
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'data')
# VARIANT：環境變數 V17_VARIANT=combo 時，用加了組合 feature 的表（step6_combo_features.py），結果寫到 results\combo\
VARIANT = os.environ.get('V17_VARIANT', '').strip()
CACHE = os.path.join(HERE, 'cache'); RES = os.path.join(HERE, 'results', VARIANT) if VARIANT else os.path.join(HERE, 'results')
for _d in (CACHE, RES):
    os.makedirs(_d, exist_ok=True)
for _p in (os.path.join(ROOT, 'v5'), os.path.join(ROOT, 'transformer'), os.path.join(ROOT, 'v8'), os.path.join(ROOT, 'v9'),
           os.path.join(ROOT, 'v10')):
    if _p not in sys.path:
        sys.path.append(_p)

PANEL = os.path.join(CACHE, {'combo': 'panel17_combo.parquet', 'ext': 'panel17_ext.parquet'}.get(VARIANT, 'panel17.parquet'))

# ------------------------------------------------------------------ 時間切分（全部事先固定，不看測試期的結果）
TRAIN_START = pd.Timestamp('2020-03-02')
SEL_TRAIN = (TRAIN_START, pd.Timestamp('2023-12-31'))     # feature selection 用的訓練期
SEL_VAL = (pd.Timestamp('2024-01-01'), pd.Timestamp('2024-12-31'))   # feature selection 用的驗證期
WF_YEARS = [2022, 2023, 2024, 2025, 2026]                 # walk-forward：每年用「那年 1/1 以前」的全部資料重訓
TEST_START = pd.Timestamp('2025-01-01')                   # 真正的樣本外：feature selection、stacking 權重都沒看過
# walk-forward 的區塊：每個區塊用「區塊開始以前」的全部資料訓練；stacking 權重用之前區塊的樣本外預測學
WF_BLOCKS = [(str(y), pd.Timestamp(f'{y}-01-01'), pd.Timestamp(f'{y}-12-31')) for y in WF_YEARS]
REPORT = [('測試期 2025-01-01 .. W0 最後一天（和 production 同一段日期）', TEST_START, 'W0_END'),
          ('測試期 2025-01-01 .. 最新', TEST_START, 'LAST'),
          ('2022 .. 2024（feature 是用 2024 選的，這段不是乾淨的樣本外，只供參考）', pd.Timestamp('2022-01-01'), pd.Timestamp('2024-12-31'))]

if VARIANT == 'recent':
    # 使用者 2026-12-06 要求：validation 改用 2026-07 到現在，訓練延到 2026-06。代價：沒有乾淨的測試期
    SEL_TRAIN = (TRAIN_START, pd.Timestamp('2026-06-30'))
    SEL_VAL = (pd.Timestamp('2026-07-01'), pd.Timestamp('2026-12-31'))
    TEST_START = pd.Timestamp('2026-07-01')
    WF_BLOCKS = [(str(y), pd.Timestamp(f'{y}-01-01'), pd.Timestamp(f'{y}-12-31')) for y in (2022, 2023, 2024, 2025)] + \
                [('2026H1', pd.Timestamp('2026-01-01'), pd.Timestamp('2026-06-30')),
                 ('2026H2', pd.Timestamp('2026-07-01'), pd.Timestamp('2026-12-31'))]
    REPORT = [('2026-07-01 .. W0 最後一天（驗證期：feature 就是用這段選的，不是樣本外）', SEL_VAL[0], 'W0_END'),
              ('2026-07-01 .. 最新（驗證期，不是樣本外）', SEL_VAL[0], 'LAST'),
              ('2025-01-01 .. 2026-06-30（模型參數是樣本外，但 feature 是用之後的資料選的）', pd.Timestamp('2025-01-01'),
               pd.Timestamp('2026-06-30'))]

# ------------------------------------------------------------------ 不是 feature 的欄位
ID_COLS = ['date', 'stock_id']
NOT_FEATURE = {'date', 'stock_id', 'top50', 'core', 'y', 'target_r', 'resid_r', 'y_resid', 'ex_today', 'ex_next1', 'ex_prev1',
               'ex_prev2', 'is_pred',
               'mkt_r',          # 當天 100 支的平均報酬 = 當天的答案，絕對不能當 feature
               'has_label', 'stale_us'}   # 程式內部用的旗標
EX4 = ('ex_today', 'ex_next1', 'ex_prev1', 'ex_prev2')

# 隨機種子固定，結果可以重現
SEED = 17


# race ver 的 C 組裡，自己爬的 40 個（race_std build_panel.py 的 K_STOCK + K_DAY）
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


def daily_rank(df, cols):
    """每天 100 支裡的百分位排名 - 0.5（範圍約 -0.5..0.5），缺值補 0"""
    R = df.groupby('date')[cols].rank(pct=True) - 0.5
    return R.fillna(0.0)


def daily_center(s, dates):
    return s - s.groupby(dates).transform('mean')


def top50_ids():
    return pd.read_csv(os.path.join(ROOT, 'sample_submission.csv'), dtype={'id': str})['id'].tolist()


def ar_from_score(score_df, P, lam=0.5):
    """score_df: columns date, stock_id, score（越大越該猜 1）。
    決策規則和 W0 相同：score > 0 猜 1、除權息前後猜 0、beta 對沖 lambda（1 = 不對沖）。回傳每天的 AR（bp）"""
    import rolling9 as R9
    ens = score_df.set_index(['date', 'stock_id'])[['score']]
    X, _ = R9.decide(ens, P, top50_ids(), lam=lam, ex_cols=EX4)
    return R9.daily_ar(X, P, 'pred'), X


def summarize(ar, name):
    ar = ar.dropna()
    out = {'name': name, 'days': len(ar), 'mean_bp': ar.mean(), 'sd_bp': ar.std(), 't': ar.mean() / ar.std() * np.sqrt(len(ar))}
    for y, g in ar.groupby(ar.index.year):
        out[str(y)] = g.mean()
    return out


def diff_t(a, b):
    d = (a - b).dropna()
    return d.mean(), d.mean() / d.std() * np.sqrt(len(d)), len(d)
