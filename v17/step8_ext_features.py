r"""
step8_ext_features.py -- 加入 race ver 爬的外部資料（race_std 的 C 組 169 個，其中 40 個是自己爬的），再做外部資料的概念組合。

  python step8_ext_features.py      建 cache\panel17_ext.parquet、results\ext\ext_catalog.csv
  （之後 run_v17.bat ext 設定 V17_VARIANT=ext 跑 step2、step3、step4、step7，結果在 results\ext\）

資料來源：..\race ver\race_std\cache\panel.pkl（race_std 11/15 建好的 feature 表，資料到 2026-11-09，
          檔案雜湊在 race_std\results\snapshot.json）。不重新爬，所以 C 組 feature 在 2026-11-10 以後是缺值。
時間規則（race_std PREREG，已用 9 天截斷測試驗證，race_std\results\leak_check_trunc.txt）：row D 只用 D 日 08:50 前公布的資料：
  * 美國的 ADR、費半、產業 ETF、美債、美元、台幣：D 以前最後一個收盤（台北時間 05:00 前）
  * FinMind 融資融券、借券、當沖：D−1 收盤後公布，往後 shift 一天
  * 日經、KOSPI 開盤跳空（n225_gap、ks11_gap）：D 日當天 08:00（台北）的開盤，比台股 09:00 早；live 要在 08:01 後才抓得到
這一步再加的組合（kx_*）只用上面這些 feature 和 v17 原本的 feature，所以不會多出 leakage。
"""
import os
import numpy as np, pandas as pd
import common17 as C

RACE_PANEL = os.path.join(C.ROOT, 'race ver', 'race_std', 'cache', 'panel.pkl')


def safe_div(a, b):
    return a / b.where(b.abs() > 1e-9)


def ext_combos(Q):
    k = {}
    g = lambda n: Q['C__' + n]
    # 融資（散戶）vs 融券 / 借券（放空）
    k['margin_m_short'] = g('margin_chg_vol') - g('short_chg_vol')
    k['margin5_m_short5'] = g('margin_chg5') - g('short_chg5')
    k['short_all_chg'] = g('short_chg_vol') + g('sbl_chg_vol')             # 融券 + 借券，總放空壓力
    k['sbl_sell_p_short'] = g('sbl_sell_vol') + g('short_chg_vol')
    k['inst_m_margin'] = (Q.foreign_net + Q.trust_net + Q.dealer_self_net) - g('margin_chg_vol')   # 法人 vs 散戶
    k['margin_x_ret1'] = g('margin_chg_vol') * Q.ret1                       # 散戶追漲 / 攤平
    k['short_x_ret1'] = g('short_chg_vol') * Q.ret1
    # 當沖
    k['dt_rel_x_ret1'] = g('daytrade_ratio_rel20') * Q.ret1
    k['dt_imb_x_intra'] = g('daytrade_imb') * Q.intraday_ret
    k['dt_ratio_m_rel'] = g('daytrade_ratio') - g('daytrade_ratio').groupby(Q.date).transform('mean')
    # ADR：昨晚美國的價格 vs 台股昨天收盤
    k['adr_ret_m_ret1'] = g('adr_ret_1') - Q.ret1
    k['adr_prem_chg_x_beta'] = g('K_adr_prem_chg_1') * Q.beta_us             # 台積電 ADR 溢價變化 x 個股對美股的敏感度
    k['tsm_x_beta'] = g('tsm_ret_1') * Q.beta_us
    # 費半、產業 ETF、亞洲開盤：大盤 / 產業訊號 x 個股曝險
    k['sox_x_beta'] = g('sox_ret_1') * Q.beta_us
    k['sox_rel_x_semi'] = g('sox_rel_ixic_1') * (Q.group == 1).astype(float)
    k['sector_x_beta'] = g('sector_ret_1') * Q.beta_us
    k['sector_rel_x_rv'] = g('sector_rel_1') * Q.resid_vol_60
    k['sector_m_sox'] = g('sector_ret_1') - g('sox_ret_1')
    k['asia_x_beta'] = g('asia_gap_mean') * Q.beta_us
    k['asia_x_absr'] = g('asia_gap_mean') * Q.absr_60
    k['asia_m_night'] = g('asia_gap_mean') - Q.night_ret                     # 亞洲開盤 vs 台指期夜盤（同一天的兩個領先訊號）
    k['night_p_sox'] = Q.night_ret + g('sox_ret_1')
    k['twd_x_beta'] = g('twd_ret_1') * Q.beta_us
    return pd.DataFrame(k, index=Q.index).replace([np.inf, -np.inf], np.nan)


def main():
    os.environ.pop('V17_VARIANT', None)
    P = pd.read_parquet(os.path.join(C.CACHE, 'panel17_combo.parquet'))
    P['date'] = pd.to_datetime(P.date).astype('datetime64[ns]'); P['stock_id'] = P.stock_id.astype(str)
    R = pd.read_pickle(RACE_PANEL)
    R['date'] = pd.to_datetime(R.date).astype('datetime64[ns]'); R['stock_id'] = R.stock_id.astype(str)
    import json
    cfe = json.load(open(os.path.join(C.ROOT, 'race ver', 'race_std', 'cache', 'features.json')))['C']
    Q = P.merge(R[['date', 'stock_id'] + cfe], on=['date', 'stock_id'], how='left')
    Q[cfe] = Q[cfe].astype('float32')
    X = ext_combos(Q); X.columns = ['kx_' + c for c in X.columns]
    const = [c for c in X.columns if X.groupby(Q.date)[c].nunique().median() <= 1]
    stock = [c for c in X.columns if c not in const]
    Rk = X[stock].groupby(Q.date).rank(pct=True) - 0.5; Rk.columns = ['xr_' + c for c in stock]
    Q = pd.concat([Q, X.astype('float32'), Rk.astype('float32')], axis=1)
    Q.to_parquet(os.path.join(C.CACHE, 'panel17_ext.parquet'), index=False)
    res = os.path.join(C.HERE, 'results', 'ext'); os.makedirs(res, exist_ok=True)
    L = Q[Q.target_r.notna() & (Q.date <= '2026-11-09')]
    cols = cfe + list(X.columns) + list(Rk.columns)
    cat = pd.DataFrame({'feature': cols, 'crawled': [c[3:] in C.C_CRAWLED if c.startswith('C__') else False for c in cols],
                        'missing_share_to_1109': [L[c].isna().mean() for c in cols]})
    cat.to_csv(os.path.join(res, 'ext_catalog.csv'), index=False)
    print(f'+ {len(cfe)} race C features ({sum(c[3:] in C.C_CRAWLED for c in cfe)} crawled), {X.shape[1]} ext combos, '
          f'{Rk.shape[1]} ranks -> {Q.shape[1]} columns; C coverage to 2026-11-09: {1 - L[cfe].isna().mean().mean():.3f}')


if __name__ == '__main__':
    main()
