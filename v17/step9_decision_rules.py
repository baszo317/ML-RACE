r"""
step9_decision_rules.py -- 用 v17 ext 的 score（G = STACK、LGB）測試不同的 0/1 決策規則。

  python step9_decision_rules.py
需要 cache\oof17_ext.parquet（run_v17.bat ext）。輸出 results\decision_rules.txt、results\decision_rules.csv

規則在 D 期（2022-2024；G 是 2023-2024，因為 stacking 第一年沒有權重）挑，V 期（2025-01-02 .. 2026-11-09）只用來確認。
所有規則都只用 09:00 前已知的資訊（score、除權息預告、夜盤、日曆、前一天以前的 beta）。

規則清單（全部在 Top50 上決定，AR = 50 支平均的 (2·pred − 1)·r）：
  TOPk_EXd      每天 score 前 k 支猜 1，其餘猜 0；除權息規則 d（4 = 當天 / 前一天 / 後一天 / 後兩天猜 0、1 = 只有當天、0 = 不用）
  SIGN_lam      score 置中後 > 0 猜 1（W0 的規則），再做 beta 對沖 lambda（1 = 不對沖）
  NIGHT_rev / NIGHT_mom   用台指期夜盤調整猜 1 的支數：k = clip(25 ∓ 8·z, 10, 40)，z = 夜盤報酬 / 前 250 個夜盤的 sd
                          rev = 夜盤跌就多猜 1（反轉，v11 T2 的想法），mom = 夜盤漲才多猜 1（順勢）
  TOM5          月初前 3 個交易日多猜 5 支 1（v11 T3）
"""
import os, warnings
import numpy as np, pandas as pd
import common17 as C

warnings.filterwarnings('ignore')
D_RANGE = (pd.Timestamp('2022-01-03'), pd.Timestamp('2024-12-31'))
V_RANGE = (pd.Timestamp('2025-01-02'), pd.Timestamp('2026-11-09'))


def nw_t(d, lags=5):
    d = np.asarray(d, float); d = d[~np.isnan(d)]; n = len(d)
    if n < 3:
        return np.nan
    e = d - d.mean(); s = e @ e / n
    for L in range(1, lags + 1):
        s += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / n
    return d.mean() / np.sqrt(s / n) if s > 0 else np.nan


def topk_ar(X, kday, ex_cols):
    """X: Top50 rows with date, stock_id, score, target_r, ex flags; kday: Series date -> k"""
    out = {}
    for d, g in X.groupby('date', sort=True):
        if g.score.isna().all() or g.target_r.isna().all():
            continue
        k = int(kday.get(d, 25))
        sc = np.where(np.isnan(g.score.values), -np.inf, g.score.values)
        s = -np.ones(len(g))
        s[np.lexsort((g.stock_id.values, -sc))[:k]] = 1
        if ex_cols:
            ex = np.zeros(len(g), bool)
            for c in ex_cols:
                ex |= g[c].values == 1
            s[ex] = -1
        r = g.target_r.values; ok = ~np.isnan(r)
        out[d] = float((s[ok] * r[ok]).mean() * 1e4)
    return pd.Series(out)


def main():
    os.environ['V17_VARIANT'] = ''
    P = C.load_panel()
    O = pd.read_parquet(os.path.join(C.CACHE, 'oof17_ext.parquet'))
    O['date'] = pd.to_datetime(O.date).astype('datetime64[ns]'); O['stock_id'] = O.stock_id.astype(str)
    O = O.merge(P[['date', 'stock_id', 'resid_r']], on=['date', 'stock_id'], how='left')
    # G = NNLS stacking（和 step4 相同）
    from scipy.optimize import nnls
    R = pd.DataFrame({k: O.groupby('date')[k].rank(pct=True) - 0.5 for k in ['LR', 'RF', 'LGB', 'L2B']})
    u = O.resid_r.clip(-0.05, 0.05).values; G = pd.Series(np.nan, index=O.index)
    for b in sorted(O.block.unique())[1:]:
        m = (O.block < b).values
        w, _ = nnls(R.values[m], u[m]); G[(O.block == b).values] = R.values[(O.block == b).values] @ w
    O['G'] = G
    sd_ref = C.daily_center(O.LGB, O.date).std()
    T50 = P.loc[P.top50.astype(bool), ['date', 'stock_id', 'target_r'] + list(C.EX4)]
    # 夜盤 z（只用之前 250 個夜盤的 sd）、月初
    nd = P.groupby('date').night_ret.first().sort_index()
    z = (nd / nd.shift(1).rolling(250, min_periods=60).std()).clip(-3, 3).fillna(0)
    dts = pd.Series(sorted(P.date.unique()))
    tom = set(dts[dts.groupby(dts.dt.to_period('M')).cumcount() < 3])

    rules = {}
    for k in (10, 15, 20, 25, 30, 35, 40):
        for exn, exc in ((4, list(C.EX4)), (1, ['ex_today']), (0, [])):
            rules[f'TOP{k}_EX{exn}'] = ('topk', pd.Series(k, index=dts.values), exc)
    rules['NIGHT_rev'] = ('topk', (25 - 8 * z).round().clip(10, 40), list(C.EX4))
    rules['NIGHT_mom'] = ('topk', (25 + 8 * z).round().clip(10, 40), list(C.EX4))
    rules['TOM5'] = ('topk', pd.Series([30 if d in tom else 25 for d in dts], index=dts.values), list(C.EX4))
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        rules[f'SIGN_lam{lam}'] = ('sign', lam, None)

    daily = {}
    for sname in ('G', 'LGB'):
        X = T50.merge(O[['date', 'stock_id', sname]].rename(columns={sname: 'score'}), on=['date', 'stock_id'], how='left')
        for rn, (kind, par, exc) in rules.items():
            if kind == 'topk':
                daily[(sname, rn)] = topk_ar(X, par, exc)
            else:
                x = O.dropna(subset=[sname]); v = C.daily_center(x[sname], x.date)
                ar, _ = C.ar_from_score(x[['date', 'stock_id']].assign(score=(v / v.std() * sd_ref).values), P, lam=par)
                daily[(sname, rn)] = ar
        print(f'{sname}: {len(rules)} rules done')
    Dd = pd.DataFrame(daily).sort_index()
    Dd.columns = [f'{a} {b}' for a, b in Dd.columns]
    Dd.to_csv(f'{C.RES}/decision_rules_daily.csv')

    rows = []
    for c in Dd.columns:
        sname, rn = c.split(' ', 1)
        dD = Dd.loc[(Dd.index >= D_RANGE[0]) & (Dd.index <= D_RANGE[1]), c].dropna()
        dV = Dd.loc[(Dd.index >= V_RANGE[0]) & (Dd.index <= V_RANGE[1]), c].dropna()
        base = f'{sname} TOP25_EX4'
        bD = Dd.loc[dD.index, base]; bV = Dd.loc[dV.index, base]
        rows.append({'score': sname, 'rule': rn, 'D': dD.mean(), 'D_days': len(dD), 'V': dV.mean(), 'V_t': nw_t(dV.values),
                     'D-base': (dD - bD).mean(), 'D-base_t': nw_t((dD - bD).values), 'V-base': (dV - bV).mean(),
                     'V-base_t': nw_t((dV - bV).values), 'V_sd': dV.std()})
    T = pd.DataFrame(rows)
    T.to_csv(f'{C.RES}/decision_rules.csv', index=False)
    lines = ['v17 ext: 0/1 decision rules. Pick on D (2022-2024; G 2023-2024), confirm on V (2025-01-02 .. 2026-11-09). bp/day.',
             'base = TOP25_EX4 (race_std rule). NW t (5 lags).', '']
    for sname in ('G', 'LGB'):
        S = T[T.score == sname].sort_values('D', ascending=False)
        best = S.iloc[0]
        dd = (Dd[f'{sname} {best.rule}'] - Dd[f'{sname} TOP25_EX4']).loc[V_RANGE[0]:V_RANGE[1]].dropna()
        M = len(S)
        # 從 M 個規則挑 D 最好的，期望高估約 sd(差) * sqrt(2 ln M) / sqrt(n)（全部規則其實一樣好時）
        dD_all = Dd[[f'{sname} {r}' for r in S.rule]].loc[D_RANGE[0]:D_RANGE[1]].dropna()
        diff_sd = (dD_all.sub(dD_all[f'{sname} TOP25_EX4'], axis=0)).std().median()
        bias = diff_sd * np.sqrt(2 * np.log(M)) / np.sqrt(len(dD_all))
        rho = S[['D', 'V']].corr(method='spearman').iloc[0, 1]
        lines += [f'== score {sname}: {M} rules, sorted by D', S.drop(columns='score').round(2).to_string(index=False), '',
                  f'chosen on D: {best.rule}  D {best.D:.2f}  ->  V {best.V:.2f}  (V - base {best["V-base"]:+.2f}, NW t {best["V-base_t"]:+.2f})',
                  f'expected optimism of the best-of-{M} on D if all rules were equal: about {bias:.2f} bp/day '
                  f'(median sd of daily differences {diff_sd:.1f} bp, {len(dD_all)} days)',
                  f'rank correlation of D and V across rules: {rho:+.2f}', '']
    txt = '\n'.join(lines)
    open(f'{C.RES}/decision_rules.txt', 'w', encoding='utf-8').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
