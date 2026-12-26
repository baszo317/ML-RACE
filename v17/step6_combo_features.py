r"""
step6_combo_features.py -- 把「概念相關」的 feature 做加、減、乘、除，產生組合 feature。

所有組合只用 row D 本來就有的 feature（都是 D 日 09:00 前已知），所以不會多出 leakage。
build_features.py 會把每個組合命名為 cx_<名稱>，再加上它在當天 100 支裡的排名 xr_cx_<名稱>。
組合是事先依概念寫好的清單（不是暴力試所有兩兩組合），避免候選太多、誤選變多。
"""
import numpy as np, pandas as pd

EPS = 1e-6


def safe_div(a, b):
    return a / b.where(b.abs() > EPS)


def combos(P):
    c = {}
    # 1. 同一個概念、不同天數：短期 - 長期（趨勢在變強還是變弱）
    c['ib20_m_ib60'] = P.intra_bias_20 - P.intra_bias_60
    c['ib60_m_ib250'] = P.intra_bias_60 - P.intra_bias_250
    c['ib20_m_ib250'] = P.intra_bias_20 - P.intra_bias_250
    c['ib250_m_ibexp'] = P.intra_bias_250 - P.intra_bias_exp
    c['gb20_m_gb60'] = P.gap_bias_20 - P.gap_bias_60
    c['gb60_m_gb250'] = P.gap_bias_60 - P.gap_bias_250
    c['ret5_m_ret20q'] = P.ret5 - P.ret20 / 4                      # 最近一週 vs 一個月的平均週報酬
    # 2. 盤中 vs 隔夜：同一段時間的盤中偏向和跳空偏向
    for n in (20, 60, 250):
        c[f'ib{n}_p_gb{n}'] = P[f'intra_bias_{n}'] + P[f'gap_bias_{n}']   # 一整天（隔夜 + 盤中）的平均報酬
        c[f'ib{n}_m_gb{n}'] = P[f'intra_bias_{n}'] - P[f'gap_bias_{n}']   # 盤中比隔夜多多少
    # 3. 除以波動（風險調整，像 Sharpe ratio）
    c['ib60_d_absr'] = safe_div(P.intra_bias_60, P.absr_60)
    c['ib250_d_absr'] = safe_div(P.intra_bias_250, P.absr_60)
    c['gb60_d_absr'] = safe_div(P.gap_bias_60, P.absr_60)
    c['gb250_d_rv'] = safe_div(P.gap_bias_250, P.resid_vol_60)
    c['gap_d_atr'] = safe_div(P.gap, P.ATR_pct)
    c['ret1_d_atr'] = safe_div(P.ret1, P.ATR_pct)
    c['intra_d_atr'] = safe_div(P.intraday_ret, P.ATR_pct)
    c['ret5_d_atr'] = safe_div(P.ret5, P.ATR_pct * np.sqrt(5))
    c['range_d_atr'] = safe_div(P.range, P.ATR_pct)                 # 昨天的振幅比平常大多少
    c['absr_d_atr'] = safe_div(P.absr_60, P.ATR_pct)
    # 4. 三大法人：合計、彼此的差、今天 vs 5 日平均（加速）
    c['inst_net'] = P.foreign_net + P.trust_net + P.dealer_self_net
    c['inst_net_5d'] = P.foreign_net_5d + P.trust_net_5d + P.dealer_self_net_5d
    c['trust_m_foreign'] = P.trust_net - P.foreign_net
    c['dealer_all'] = P.dealer_self_net + P.dealer_hedge_net
    c['foreign_acc'] = P.foreign_net - P.foreign_net_5d
    c['trust_acc'] = P.trust_net - P.trust_net_5d
    c['dealer_acc'] = P.dealer_self_net - P.dealer_self_net_5d
    c['inst_x_ret1'] = c['inst_net'] * P.ret1                         # 法人買 + 股價漲（同向）或背離
    # 5. 價量：量能確認
    c['vol_x_ret1'] = P.vol_ratio * P.ret1
    c['amt_x_intra'] = P.amt_ratio * P.intraday_ret
    c['vol_x_gap'] = P.vol_ratio * P.gap
    c['shadow_diff'] = P.upper_shadow - P.lower_shadow
    c['trade_size_x_ret1'] = P.avg_trade_size * P.ret1                 # 大單推動的漲跌
    # 6. 個股對大盤訊號的曝險：beta × 大盤訊號
    c['beta_x_night'] = P.beta_us * P.night_ret
    c['beta_x_twii'] = P.beta_us * P.twii_ret1
    c['beta_x_mkt5'] = P.beta_us * P.mkt_intra_5
    c['rv_x_night'] = P.resid_vol_60 * P.night_ret
    c['absr_x_vix'] = P.absr_60 * P.us_vix_chg
    # 7. 位置 × 動能
    c['hi52_x_ret20'] = P.hi52 * P.ret20
    c['sma_m_bb'] = P.close_SMA30 - (P.BB_pctb - 0.5) * P.BB_width
    c['rsi_x_vol'] = (P.RSI - 50) * P.vol_ratio
    c['sector_m_mkt'] = P.sector_intra_prev - P.mkt_intra_prev          # 產業相對大盤
    return pd.DataFrame(c, index=P.index).replace([np.inf, -np.inf], np.nan)
