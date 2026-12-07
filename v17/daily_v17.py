r"""
daily_v17.py -- v17 每天的上傳檔（和 race ver 的 race_live.py 一樣的用法）。

模型（--model，預設 deep）：
  deep  LGB_DEEP 單獨（LightGBM 葉子 63、每片葉子至少 200 個樣本，= step10），2026-12-06 使用者決定改用這個
  g     ext G = 0.235 排名(LR) + 0.765 排名(LGB)（4.9 節，原本的版本）
輸出檔名帶模型名稱：out\submission_v17_deep_MMDD.csv 或 out\submission_v17_g_MMDD.csv

  python daily_v17.py predict              早上：建 feature 表 -> （需要時）重訓模型 -> 預測今天（-1 placeholder 日）
                                           -> Top25 + 除權息規則 -> out\submission_v17_<model>_MMDD.csv（上傳這個）
  python daily_v17.py predict --retrain now    不管模型多舊都先重訓
  python daily_v17.py predict --force      FATAL 檢查確認是誤報後，仍然寫出上傳檔
  python daily_v17.py check                一致性測試：live 程式算出的 feature / 預測 / 0-1 決策，和 backtest（cache\oof17_ext.parquet、
                                           cache\panel17_ext.parquet）是否相同。結果寫到 results\ext\live_check_<model>.txt

模型（全部事先固定，不在每天調整）：
  * feature：results\ext\selected_features.json 的 59 個（step3 用 V17_VARIANT=ext 選的）
  * base model：LR 和 LGB，參數和 step4_walkforward.py 完全相同（RF、L2B 在 stacking 的權重是 0，所以不用訓練）
  * G = w_LR * 排名(LR) + w_LGB * 排名(LGB)，排名 = 當天 100 支的百分位 - 0.5；
    w 用 results\ext\stack_weights.csv 最後一列（2026 年那列：用 2022..2025 的樣本外預測做 NNLS，LR 0.235、LGB 0.765）
  * 訓練資料：2020-03-02 到最後一個有答案的日子（擴張窗）。模型存在 models_live\，
    最後一次訓練之後又多了 20 個有答案的交易日（約一個月）就自動重訓（--retrain auto，預設）
  * 0/1 決策：Top50 依 G 排序（同分用股票代號），前 25 名猜 1；除權息當天、前一天、後 1、2 天猜 0（= race ver）

資料（每天要先更新，daily_v17.bat 會做）：
  * 比賽資料 data\（早上下載的 zip，transformer\update_data.py 合併，最後一天是 -1 placeholder）
  * race ver 爬的外部資料 race ver\race_live\ext（fetch_live.py；這裡只讀，不改 race ver 的任何程式或 cache）
  * 除權息表（v5\fetch_exdiv.py）、台指期夜盤（v7\fetch\fetch_night_session.py）
C 組 feature 用 race ver 的 build_panel 函式計算（和 race_live\livelib.build_panel_C 同樣的步驟），但結果存在 v17\cache\，
不會寫 race_live\cache。
"""
import os, sys, json, time, argparse, pickle, hashlib, warnings
import numpy as np, pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.pop('V17_VARIANT', None)
sys.path.insert(0, HERE)
import common17 as C                                                  # noqa: E402
from step6_combo_features import combos                               # noqa: E402
from step8_ext_features import ext_combos                             # noqa: E402

RACE_LIVE = os.path.join(C.ROOT, 'race ver', 'race_live')
RES_EXT = os.path.join(HERE, 'results', 'ext')
MODELS = os.path.join(HERE, 'models_live')
OUT = os.path.join(HERE, 'out')
LIVE_PANEL = os.path.join(C.CACHE, 'live17_panel.pkl')
RETRAIN_EVERY = 20                 # 有答案的交易日
K_TOP = 25
LGB_PRM = dict(objective='binary', learning_rate=0.02, num_leaves=15, min_data_in_leaf=500, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=C.SEED)   # = step4_walkforward.py
LGB_PRMS = {'LGB': LGB_PRM, 'LGB_DEEP': dict(LGB_PRM, num_leaves=63, min_data_in_leaf=200)}  # LGB_DEEP = step10 / step5
MODEL = 'deep'                     # main() 依 --model 設定


def livelib():
    """race ver\\race_live\\livelib.py（只 import）：它會把 build_panel 的外部資料路徑指到 race_live\\ext"""
    if RACE_LIVE not in sys.path:
        sys.path.insert(0, RACE_LIVE)
    import livelib as LL
    return LL


def log_to(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def log(msg):
        line = f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}'
        print(line, flush=True)
        with open(path, 'a', encoding='utf-8') as fh:
            fh.write(line + '\n')
    return log


# ------------------------------------------------------------------ fixed model definition
def model_spec():
    """回傳 (features, {base model: 權重}, 說明)"""
    feats = json.load(open(os.path.join(RES_EXT, 'selected_features.json'), encoding='utf-8'))['features']
    if MODEL == 'deep':
        return feats, {'LGB_DEEP': 1.0}, 'LGB_DEEP alone (step10)'
    W = pd.read_csv(os.path.join(RES_EXT, 'stack_weights.csv'))
    row = W.iloc[-1]
    w = {k: float(row[k]) for k in ('LR', 'RF', 'LGB', 'L2B')}
    s = sum(w.values())
    w = {k: v / s for k, v in w.items() if v > 1e-9}
    if not set(w) <= {'LR', 'LGB'}:
        raise SystemExit(f'stack weights {w}: only LR and LGB are implemented in daily_v17.py')
    return feats, w, f'ext G, weights of the {int(row["year"])} row of stack_weights.csv: ' + ', '.join(f'{k} {v:.3f}' for k, v in w.items())


# ------------------------------------------------------------------ panel
def fingerprint():
    """每個輸入檔的大小 + 修改時間（比賽資料、race_live\\ext、夜盤）+ v17 程式和 feature 清單"""
    LL = livelib()
    h = hashlib.sha256(LL.fingerprint(C.DATA).encode())
    for f in ('daily_v17.py', 'step6_combo_features.py', 'step8_ext_features.py', os.path.join('results', 'ext', 'selected_features.json')):
        st = os.stat(os.path.join(HERE, f)); h.update(f'{f}|{st.st_size}|{int(st.st_mtime)}'.encode())
    return h.hexdigest()[:20]


def c_block(P, log):
    """race ver 的 C 組 169 個 feature（= livelib.build_panel_C 的計算，輸入是同一張 v9 core 表）"""
    LL = livelib(); B = LL.B
    ids, top50 = B.read_info(C.DATA)
    dates = pd.DatetimeIndex(sorted(P.date.unique())).astype('datetime64[ns]')
    long = B.read_market_long(C.DATA, ids)
    gdf = B.read_global(C.DATA)
    W = B.wide(long, dates, ids)
    G = gdf.set_index('date').reindex(dates).ffill()
    CAL = B.calendar_feats(dates, C.DATA)
    NIGHT = B.tx_night(P).reindex(dates)
    FC, _ = B.feat_C(W, G, CAL, NIGHT, dates, ids, top50)
    grp = P.groupby('stock_id')['group'].last().to_dict()
    FK, _, cov = B.feat_K(W, dates, ids, grp, None, log=log)
    FC = FC.join(FK, how='left')
    feats = list(FC.columns)
    if feats != LL.c_features():
        raise RuntimeError(f'C columns differ from race_std features.json: {sorted(set(feats) ^ set(LL.c_features()))[:10]}')
    idx = pd.MultiIndex.from_arrays([P.date, P.stock_id], names=['date', 'stock_id'])
    return pd.DataFrame(FC.reindex(idx).to_numpy(np.float32), columns=feats, index=P.index), cov


def build_panel(log, use_cache=True):
    """v17 ext 的 feature 表（= step1 + step6 + step8，但 C 組用今天的 race_live\\ext 重算，而且包含今天的 placeholder 日）"""
    fp = fingerprint()
    meta = LIVE_PANEL + '.json'
    if use_cache and os.path.exists(LIVE_PANEL) and os.path.exists(meta):
        m = json.load(open(meta, encoding='utf-8'))
        if m.get('fingerprint') == fp:
            log(f'panel: cached ({m["rows"]} rows, built {m["built"]})')
            return pd.read_pickle(LIVE_PANEL)
    t0 = time.time()
    LL = livelib()
    if not os.path.isdir(os.path.join(LL.EXT, 'yahoo')):
        raise SystemExit(f'FATAL {LL.EXT} has no crawled data: run race ver\\race_live\\race_daily.bat once first')
    import rolling9 as R9
    from alpha158 import add_alpha158
    P = R9.build_core(C.DATA)
    P['date'] = P['date'].astype('datetime64[ns]'); P['stock_id'] = P.stock_id.astype(str)
    P, nxt, ids_next = R9.fix_ex_next(P, C.DATA)
    log(f'panel: core {P.shape}; ex_next1 of {P.date.max().date()} from the calendar: next trading day {nxt.date()}, '
        f'ex-dividend {ids_next}  ({time.time() - t0:.0f}s)')
    CB, cov = c_block(P, log)
    log(f'panel: C block {CB.shape[1]} columns  ({time.time() - t0:.0f}s)')
    P = add_alpha158(P, C.DATA)
    P = pd.concat([P.reset_index(drop=True), CB.reset_index(drop=True)], axis=1) if len(P) == len(CB) else None
    if P is None:
        raise RuntimeError('Alpha158 changed the number of rows')
    P = P[P.date >= C.TRAIN_START].reset_index(drop=True)
    fc = C.all_features(P)
    P[fc] = P[fc].astype('float32')                         # = step1（float32 讓 LightGBM 的分箱和 backtest 相同）
    X = combos(P); X.columns = ['cx_' + k for k in X.columns]
    R = X.groupby(P.date).rank(pct=True) - 0.5; R.columns = ['xr_' + k for k in X.columns]
    P = pd.concat([P, X.astype('float32'), R.astype('float32')], axis=1)
    K = ext_combos(P); K.columns = ['kx_' + c for c in K.columns]
    const = [c for c in K.columns if K.groupby(P.date)[c].nunique().median() <= 1]
    stock = [c for c in K.columns if c not in const]
    Rk = K[stock].groupby(P.date).rank(pct=True) - 0.5; Rk.columns = ['xr_' + c for c in stock]
    P = pd.concat([P, K.astype('float32'), Rk.astype('float32')], axis=1)
    P.to_pickle(LIVE_PANEL + '.tmp'); os.replace(LIVE_PANEL + '.tmp', LIVE_PANEL)
    json.dump(dict(fingerprint=fp, rows=int(len(P)), built=time.strftime('%Y-%m-%d %H:%M:%S'), coverage=cov,
                   secs=round(time.time() - t0, 1)), open(meta, 'w', encoding='utf-8'))
    log(f'panel: built {P.shape}  ({time.time() - t0:.0f}s)')
    return P


def labelled_days(P):
    m = P.top50.astype(bool) & P.target_r.notna() & P.resid_r.notna()
    return pd.DatetimeIndex(sorted(P.loc[m, 'date'].unique()))


# ------------------------------------------------------------------ models (= step4 fit_lr / fit_lgb, saved to disk)
def train_models(P, feats, w, d_end, log):
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    t0 = time.time()
    T = C.labelled(P)
    T = T[(T.date >= C.TRAIN_START) & (T.date <= d_end)]
    b = {'train_end': str(pd.Timestamp(d_end).date()), 'feats': feats, 'weights': w, 'n_train': int(len(T)),
         'train_days': int(T.date.nunique()), 'trained_at': time.strftime('%Y-%m-%d %H:%M:%S')}
    if 'LR' in w:
        lo, hi = T[feats].quantile(0.01), T[feats].quantile(0.99)
        Z = T[feats].clip(lo, hi, axis=1); mu, sd = Z.mean(), Z.std().replace(0, 1)
        m = LogisticRegression(C=1.0, max_iter=2000).fit(((Z - mu) / sd).fillna(0).values, T.y_resid.astype(int),
                                                         sample_weight=C.sample_weight(T.resid_r.values))
        b['LR'] = dict(model=m, lo=lo, hi=hi, mu=mu, sd=sd)
    for k in [k for k in w if k in LGB_PRMS]:
        dd = np.sort(T.date.unique()); cut = dd[-120]
        A, V = T[T.date < cut], T[T.date >= cut]
        ds = lambda D: lgb.Dataset(D[feats].values, D.y_resid.astype(int).values, weight=C.sample_weight(D.resid_r.values),
                                   free_raw_data=False)
        m = lgb.train(LGB_PRMS[k], ds(A), 1000, valid_sets=[ds(V)], callbacks=[lgb.early_stopping(100, verbose=False)])
        n = max(m.best_iteration, 20)
        m = lgb.train(LGB_PRMS[k], ds(T), n)
        b[k] = dict(model_str=m.model_to_string(), rounds=n)
    b['secs'] = round(time.time() - t0, 1)
    log(f'models: trained on {b["n_train"]} rows ({b["train_days"]} days) up to {b["train_end"]}'
        + ''.join(f', {k} {b[k]["rounds"]} rounds' for k in LGB_PRMS if k in b) + f'  ({b["secs"]}s)')
    return b


def model_file(d_end):
    return os.path.join(MODELS, f'v17ext_{MODEL}_{pd.Timestamp(d_end).strftime("%Y%m%d")}.pkl')


def saved_models():
    if not os.path.isdir(MODELS):
        return []
    pre = f'v17ext_{MODEL}_'
    return sorted(pd.Timestamp(f[len(pre):len(pre) + 8]) for f in os.listdir(MODELS) if f.startswith(pre) and f.endswith('.pkl'))


def get_models(P, feats, w, t, retrain, log):
    """模型：只用 t 之前有答案的日子訓練。auto = 最新的模型落後 >= RETRAIN_EVERY 個有答案日才重訓"""
    lab = labelled_days(P); lab = lab[lab < pd.Timestamp(t)]
    last = lab[-1]
    have = [d for d in saved_models() if d <= last]
    newest = have[-1] if have else None
    age = int(((lab > newest) & (lab <= last)).sum()) if newest is not None else None
    if retrain == 'now' or newest is None or (retrain == 'auto' and age >= RETRAIN_EVERY):
        if retrain == 'none':
            raise SystemExit('FATAL --retrain none but no saved model')
        b = train_models(P, feats, w, last, log)
        os.makedirs(MODELS, exist_ok=True)
        with open(model_file(last) + '.tmp', 'wb') as fh:
            pickle.dump(b, fh)
        os.replace(model_file(last) + '.tmp', model_file(last))
        return b
    with open(model_file(newest), 'rb') as fh:
        b = pickle.load(fh)
    if b['feats'] != feats or b['weights'] != w:
        log('models: saved model has other features / weights; retraining')
        return get_models(P, feats, w, t, 'now', log)
    log(f'models: using the model trained up to {b["train_end"]} ({age} labelled days old; retrain at {RETRAIN_EVERY})')
    return b


def predict(b, D):
    """D：同一天（或多天）的 100 支。回傳 DataFrame：p_LR、p_LGB、各自的當天排名、G"""
    import lightgbm as lgb
    feats = b['feats']; out = D[['date', 'stock_id']].copy()
    if 'LR' in b:
        r = b['LR']
        X = ((D[feats].clip(r['lo'], r['hi'], axis=1) - r['mu']) / r['sd']).fillna(0).values
        out['p_LR'] = r['model'].predict_proba(X)[:, 1]
    for k in LGB_PRMS:
        if k in b:
            out['p_' + k] = lgb.Booster(model_str=b[k]['model_str']).predict(D[feats].values)
    out['G'] = 0.0
    for k, wk in b['weights'].items():
        out['r_' + k] = out.groupby('date')['p_' + k].rank(pct=True) - 0.5
        out['G'] += wk * out['r_' + k]
    return out


def decide_top25(rows, k=K_TOP):
    """一天：Top50 依 G 排序（同分用股票代號）前 k 名 = 1；除權息（當天、前一天、後 1、2 天）= 0（= livelib.decide_top25）"""
    X = rows[rows.top50.astype(bool)].sort_values('stock_id').reset_index(drop=True)
    sc = X.G.to_numpy(float); sc = np.where(np.isnan(sc), -np.inf, sc)
    order = np.lexsort((X.stock_id.to_numpy(), -sc))
    pred = np.zeros(len(X), int); pred[order[:min(k, len(X))]] = 1
    ex = np.zeros(len(X), bool)
    for c in C.EX4:
        ex |= X[c].to_numpy() == 1
    rank = np.empty(len(X), int); rank[order] = np.arange(1, len(X) + 1)
    X['rank'] = rank; X['top25'] = pred.copy(); X['ex_rule'] = ex.astype(int)
    pred[ex] = 0
    X['pred'] = pred
    return X.sort_values('rank').reset_index(drop=True)


def write_submission(dec, t, tag=''):
    ids = pd.read_csv(os.path.join(C.ROOT, 'sample_submission.csv'), dtype=str, encoding='utf-8-sig').iloc[:, 0].str.strip().tolist()
    m = dec.set_index('stock_id').pred
    missing = [i for i in ids if i not in m.index]
    if missing:
        raise RuntimeError(f'no prediction for {missing}')
    col = pd.Timestamp(t).strftime('%Y-%m-%d')
    sub = pd.DataFrame({'id': ids, col: [int(m[i]) for i in ids]})
    os.makedirs(OUT, exist_ok=True)
    f = os.path.join(OUT, f'submission_v17_{MODEL}_{pd.Timestamp(t).strftime("%m%d")}{tag}.csv')
    sub.to_csv(f + '.tmp', index=False, encoding='utf-8'); os.replace(f + '.tmp', f)
    return f


# ------------------------------------------------------------------ checks
def ext_checks(t, last_lab, add):
    LL = livelib()

    def last_date(f):
        try:
            return pd.to_datetime(pd.read_csv(f, usecols=['date'])['date']).max()
        except Exception:
            return None
    y = os.path.join(LL.EXT, 'yahoo')
    us = [d for d in (last_date(os.path.join(y, f + '.csv')) for f in ('SPY', 'TSM')) if d is not None]
    exp_us = (pd.Timestamp(t) - pd.offsets.BDay(1)).normalize()
    if not us or min(us) < exp_us:
        add('WARN', f'U.S. data (race_live\\ext\\yahoo) ends {min(us).date() if us else "?"}, expected {exp_us.date()} '
                    f'(run race_live\\fetch_live.py --yahoo after 05:00; a U.S. holiday is fine)')
    fm = os.path.join(LL.EXT, 'finmind')
    for ds in ('TaiwanStockMarginPurchaseShortSale', 'TaiwanDailyShortSaleBalances', 'TaiwanStockDayTrading'):
        dd = [d for d in (last_date(os.path.join(fm, ds, f)) for f in ('2330.csv', '2317.csv', '2454.csv')) if d is not None]
        if not dd or max(dd) < pd.Timestamp(last_lab):
            add('WARN', f'FinMind {ds} ends {max(dd).date() if dd else "?"}, before {pd.Timestamp(last_lab).date()} '
                        f'(FinMind publishes it about 21:30) -> those features are missing today')


def cmd_predict(a):
    log = log_to(os.path.join(HERE, 'results', 'ext', 'live.log'))
    feats, w, wdesc = model_spec()
    items = []
    add = lambda lvl, msg: items.append((lvl, msg))
    P = build_panel(log, use_cache=not a.rebuild)
    lab = labelled_days(P)
    days = pd.DatetimeIndex(sorted(P.date.unique()))
    ph = days[days > lab[-1]]
    if not len(ph):
        log(f'FATAL no -1 placeholder day after the last labelled day {lab[-1].date()}: download this morning\'s zip and '
            f'run transformer\\update_data.py first')
        return 1
    t = ph[-1]
    import rolling9 as R9
    nxt = R9.next_trading_day(lab[-1], C.DATA)
    if pd.Timestamp(nxt) != t or len(ph) > 1:
        add('FATAL', f'the day to predict {t.date()} is not the trading day after the last labelled day {lab[-1].date()} '
                     f'(calendar {pd.Timestamp(nxt).date()}; placeholder days {[str(x.date()) for x in ph]})')
    ext_checks(t, lab[-1], add)
    rows = P[P.date == t]
    prev = P[P.date == lab[-1]]
    t50, p50 = rows[rows.top50.astype(bool)], prev[prev.top50.astype(bool)]
    gone = [f for f in feats if t50[f].isna().all() and p50[f].notna().any()]
    if gone:
        add('WARN', f'{len(gone)} of the {len(feats)} features are missing for every Top50 stock today but not yesterday: {gone}')
    ms, ms_prev = float(t50[feats].isna().to_numpy().mean()), float(p50[feats].isna().to_numpy().mean())
    if ms > 0.20:
        add('FATAL', f'{ms:.0%} of the feature values of the Top50 are missing today (yesterday {ms_prev:.0%})')
    if any(l == 'FATAL' for l, _ in items) and not a.force:
        for l, m in items:
            log(f'{l:5s} {m}')
        log('FATAL: no upload file written (python daily_v17.py predict --force after checking it is a false alarm)')
        return 1
    b = get_models(P, feats, w, t, a.retrain, log)
    if pd.Timestamp(b['train_end']) >= t:
        add('FATAL', f'model trained up to {b["train_end"]} is not before {t.date()}')
    S = predict(b, rows).merge(rows[['date', 'stock_id', 'top50'] + list(C.EX4)], on=['date', 'stock_id'])
    dec = decide_top25(S)
    n50, ones = len(dec), int(dec.pred.sum())
    if n50 != 50:
        add('FATAL', f'{n50} Top50 rows on {t.date()} (expected 50)')
    if not 15 <= ones <= 25:
        add('FATAL', f'{ones} ones (expected 15..25)')
    if any(l == 'FATAL' for l, _ in items) and not a.force:
        for l, m in items:
            log(f'{l:5s} {m}')
        log('FATAL: no upload file written')
        return 1
    f = write_submission(dec, t, a.tag)
    tag = MODEL + '_' + t.strftime('%m%d') + a.tag
    cols = ['rank', 'stock_id', 'G'] + [c for c in dec.columns if c.startswith(('p_', 'r_'))] + ['top25', 'ex_rule'] + list(C.EX4) + ['pred']
    dec[cols].to_csv(os.path.join(OUT, f'pred_v17_{tag}.csv'), index=False, encoding='utf-8-sig')
    lines = [f'v17 {MODEL} ({wdesc}), day to predict {t.date()} (written {time.strftime("%Y-%m-%d %H:%M:%S")})',
             f'labelled data up to {lab[-1].date()}; model trained up to {b["train_end"]} ({b["n_train"]} rows); '
             f'{len(feats)} features',
             f'missing feature values of the Top50 today {ms:.1%} (yesterday {ms_prev:.1%})',
             f'ones {ones} (Top25 {int(dec.top25.sum())}, ex-dividend rule turned {int((dec.top25 & dec.ex_rule).sum())} to 0)',
             f'upload file: {f}', '', 'checks:'] + ([f'{l:5s} {m}' for l, m in items] or ['  none']) + ['', 'Top50 by G:']
    for _, r in dec.iterrows():
        lines.append(f'{int(r["rank"]):3d} {r.stock_id:>6s} G {r.G:+.4f}  ' + ('1' if r.pred else '0') + ('  ex-dividend' if r.ex_rule else ''))
    txt = '\n'.join(lines)
    open(os.path.join(OUT, f'report_v17_{tag}.txt'), 'w', encoding='utf-8').write(txt + '\n')
    print('\n' + txt)
    log(f'wrote {f}: {ones} ones' + (' (WARN above)' if items else ''))
    return 0


# ------------------------------------------------------------------ consistency with the backtest
def cmd_check(a):
    """1. feature：live 表 vs backtest 表（panel17_ext，C 組是 race_std 11/09 的快照），比 59 個 feature
       2. 模型：用和 backtest 2026 年那一格相同的訓練資料（< 2026-01-01）訓練，預測 live 表，和 oof17_ext 的 LR / LGB / G / 0-1 比
       3. live 的做法（每天只用前一天以前的資料，模型每 20 天重訓）在最近的日子算 AR，和 backtest 的 AR 比"""
    out = []
    pr = lambda s='': (print(s, flush=True), out.append(s))
    log = lambda m: pr(m)
    feats, w, _ = model_spec()
    P = build_panel(log, use_cache=not a.rebuild)
    Bt = pd.read_parquet(os.path.join(C.CACHE, 'panel17_ext.parquet'), columns=['date', 'stock_id'] + feats + list(C.EX4))
    Bt['date'] = pd.to_datetime(Bt.date).astype('datetime64[ns]'); Bt['stock_id'] = Bt.stock_id.astype(str)
    a0, a1 = pd.Timestamp('2026-01-01'), pd.Timestamp('2026-11-09')          # race_std 快照的最後一天
    M = P[['date', 'stock_id'] + feats + list(C.EX4)].merge(Bt, on=['date', 'stock_id'], suffixes=('', '_bt'))
    M = M[(M.date >= a0) & (M.date <= a1)]
    pr(f'== 1. features, live panel vs backtest panel, {a0.date()}..{a1.date()} ({M.date.nunique()} days, {len(M)} rows)')
    bad = 0
    for f in feats + list(C.EX4):
        x, y = M[f].astype(float), M[f + '_bt'].astype(float)
        both = x.notna() & y.notna()
        same = (np.isclose(x, y, rtol=1e-4, atol=1e-6) | (x.isna() & y.isna())).mean()
        if same < 0.9999:
            bad += 1
            pr(f'   {f:<28} identical {same:.4f}  nan live {x.isna().mean():.3f} / bt {y.isna().mean():.3f}  '
               f'corr {np.corrcoef(x[both], y[both])[0, 1]:.4f}')
    pr(f'   {len(feats) + 4 - bad} of {len(feats) + 4} columns identical (>= 99.99% of rows); the rest listed above')

    O = pd.read_parquet(os.path.join(C.CACHE, 'oof17_ext.parquet'))
    if MODEL == 'deep':
        O = O.merge(pd.read_parquet(os.path.join(C.CACHE, 'oof17_ext_more.parquet')), on=['date', 'stock_id'])
    O['date'] = pd.to_datetime(O.date).astype('datetime64[ns]'); O['stock_id'] = O.stock_id.astype(str)
    O = O[O.date >= a0]
    ks = list(w)
    for k in ks:
        O['r_' + k] = O.groupby('date')[k].rank(pct=True) - 0.5
    O['G'] = sum(wk * O['r_' + k] for k, wk in w.items())
    pr(f'\n== 2. models trained on labelled days before {a0.date()} (= the backtest 2026 block), predicting the live panel')
    b = train_models(P, feats, w, a0 - pd.Timedelta(days=1), log)
    D = P[(P.date >= a0) & P.target_r.notna()]
    S = predict(b, D).merge(O[['date', 'stock_id'] + ks + ['G']], on=['date', 'stock_id'], suffixes=('', '_bt'))
    S = S.merge(P[['date', 'stock_id', 'top50', 'target_r'] + list(C.EX4)], on=['date', 'stock_id'])
    for per, (x0, x1) in (('to 11-09 (same C data)', (a0, a1)), ('after 11-09 (backtest C missing)', (a1 + pd.Timedelta(days=1), S.date.max()))):
        s = S[(S.date >= x0) & (S.date <= x1)]
        if not len(s):
            continue
        pr(f'   {per}: {s.date.nunique()} days')
        for k in ks:
            pr(f'     {k}: max |p - p_bt| {np.abs(s["p_" + k] - s[k]).max():.2e}, corr {np.corrcoef(s["p_" + k], s[k])[0, 1]:.6f}')
        agree, ar_live, ar_bt = [], [], []
        for d, g in s.groupby('date'):
            dl = decide_top25(g).set_index('stock_id')
            db = decide_top25(g.drop(columns='G').rename(columns={'G_bt': 'G'})).set_index('stock_id')
            agree.append((dl.pred == db.pred.reindex(dl.index)).mean())
            tr = g.set_index('stock_id').target_r
            ar_live.append(((2 * dl.pred - 1) * tr.reindex(dl.index)).mean() * 1e4)
            ar_bt.append(((2 * db.pred - 1) * tr.reindex(db.index)).mean() * 1e4)
        pr(f'     0/1 identical on {np.mean(agree):.4f} of the Top50 x days; days fully identical {np.mean(np.array(agree) == 1):.3f}')
        pr(f'     AR (Top25 + ex-dividend): live {np.mean(ar_live):.2f} bp/day, backtest {np.mean(ar_bt):.2f} bp/day')

    n = a.days
    lab = labelled_days(P)
    test = lab[-n:]
    pr(f'\n== 3. live procedure on the last {n} labelled days {test[0].date()}..{test[-1].date()} '
       f'(each day: model trained on labelled days before it, retrained every {RETRAIN_EVERY} labelled days)')
    rows = []
    starts = list(range(0, n, RETRAIN_EVERY))
    for i0 in starts:
        d_end = lab[lab < test[i0]][-1]
        b = train_models(P, feats, w, d_end, log)
        for d in test[i0:i0 + RETRAIN_EVERY]:
            g = predict(b, P[P.date == d]).merge(P.loc[P.date == d, ['date', 'stock_id', 'top50', 'target_r'] + list(C.EX4)],
                                                 on=['date', 'stock_id'])
            dl = decide_top25(g).set_index('stock_id')
            rows.append({'date': d, 'train_end': d_end.date(),
                         'AR_live': ((2 * dl.pred - 1) * g.set_index('stock_id').target_r.reindex(dl.index)).mean() * 1e4})
    R = pd.DataFrame(rows).set_index('date')
    std = os.path.join(HERE, 'results', 'race_std_eval_daily.csv')
    col = 'v17 ext G'
    if MODEL == 'deep':
        std, col = os.path.join(RES_EXT, 'ext_more_daily.csv'), 'LGB_DEEP'
    if os.path.exists(std):
        X = pd.read_csv(std, index_col=0, parse_dates=True)
        if col in X:
            R['AR_backtest'] = X[col].reindex(R.index)
    pr(R.round(2).to_string())
    pr(f'   mean AR live {R.AR_live.mean():.2f} bp/day over {len(R)} days')
    pr(f'   (model {MODEL}; backtest column {col}: {R.AR_backtest.mean():.2f} bp/day)' if 'AR_backtest' in R else '')
    open(os.path.join(RES_EXT, f'live_check_{MODEL}.txt'), 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['predict', 'check'])
    ap.add_argument('--model', choices=['deep', 'g'], default='deep', help='deep = LGB_DEEP alone (default), g = ext G (LR + LGB)')
    ap.add_argument('--retrain', choices=['auto', 'now', 'none'], default='auto')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--rebuild', action='store_true', help='rebuild the feature table even if no input file changed')
    ap.add_argument('--tag', default='')
    ap.add_argument('--days', type=int, default=40, help='check: number of recent labelled days for part 3')
    a = ap.parse_args()
    global MODEL
    MODEL = a.model
    return cmd_predict(a) if a.cmd == 'predict' else cmd_check(a)


if __name__ == '__main__':
    sys.exit(main())
