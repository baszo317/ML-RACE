r"""exch22.py -- 交易所公開的每日資料（全市場一天一個檔），每個網站自己一條線、慢慢抓，不和別人搶：
 mi   證交所 MI_INDEX   每日收盤行情：收盤時最後揭示的買價、買量、賣價、賣量
 bft  證交所 BFT41U     盤後定價交易（14:00-14:30）：成交量、沒成交的買量和賣量
 otc  櫃買中心每日行情：最後買價、買量、賣價、賣量
每個月存一個 parquet 到 ext\exch\<kind>\YYYYMM.parquet；可以中斷再續。  python exch22.py <從> <到> <kind ...>"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, json, time, threading; sys.dont_write_bytecode = True
sys.path[:0] = [ROOT + '/race ver/race_std/research']
import fetch_ext as FE, pandas as pd, numpy as np
A, B, KINDS = sys.argv[1], sys.argv[2], sys.argv[3:]
def days(a, b):
    f = 'ext/price/2330.parquet'; d = pd.to_datetime(pd.read_parquet(f).date) if os.path.exists(f) else pd.to_datetime(pd.read_csv(ROOT + '/data/market/2330.csv').date)
    d = d[(d >= a) & (d <= b)]; return sorted(d.dt.strftime('%Y%m%d'))
def num(x):
    x = str(x).replace(',', '').strip()
    try: return float(x)
    except ValueError: return np.nan
def rows(kind, day):
    if kind in ('mi', 'bft'):
        u = 'https://www.twse.com.tw/rwd/zh/afterTrading/' + (f'MI_INDEX?date={day}&type=ALLBUT0999&response=json' if kind == 'mi' else f'BFT41U?date={day}&selectType=ALL&response=json')
    else: u = f'https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes?date={day[:4]}%2F{day[4:6]}%2F{day[6:]}&type=EW&response=json'
    j = json.loads(FE.http(u, timeout=60).decode('utf-8'))
    if kind != 'otc' and j.get('stat') != 'OK': return []
    if str(j.get('date', day)).replace('/', '') != day: return []
    for x in (j.get('tables') or [j]):
        f = [str(c).strip() for c in (x.get('fields') or [])]
        if not x.get('data') or f[0] not in ('證券代號', '代號'): continue
        ix = {c: i for i, c in enumerate(f)}; g = lambda r, *n: next((num(r[ix[c]]) for c in n if c in ix), np.nan)      # noqa: E731
        R = [r for r in x['data'] if len(r[0].strip()) == 4 and r[0].strip().isdigit()]
        if kind == 'bft': return [(day, r[0].strip(), g(r, '成交數量'), g(r, '成交筆數'), g(r, '成交價'), g(r, '最後揭示買量'), g(r, '最後揭示賣量')) for r in R]
        return [(day, r[0].strip(), g(r, '成交股數'), g(r, '成交筆數'), g(r, '成交金額', '成交金額(元)'), g(r, '開盤價', '開盤'), g(r, '最高價', '最高'), g(r, '最低價', '最低'), g(r, '收盤價', '收盤'),
                 g(r, '最後揭示買價', '最後買價'), g(r, '最後揭示買量', '最後買量(千股)', '最後買量(張數)'), g(r, '最後揭示賣價', '最後賣價'), g(r, '最後揭示賣量', '最後賣量(千股)', '最後賣量(張數)')) for r in R]
    return []
COL = {'bft': ['date', 'stock_id', 'ah_vol', 'ah_n', 'ah_px', 'ah_bid', 'ah_ask']}; COL['mi'] = COL['otc'] = ['date', 'stock_id', 'vol', 'n', 'amt', 'open', 'high', 'low', 'close', 'bid', 'bidv', 'ask', 'askv']
def run(kinds, gap):
    for kind in kinds:
        D = days(A, B); M = sorted({d[:6] for d in D}); os.makedirs(f'ext/exch/{kind}', exist_ok=True); bad = waits = 0; t0 = time.time(); n = 0
        for m in M:
            f = f'ext/exch/{kind}/{m}.parquet'
            if os.path.exists(f): continue
            R = []; miss = []
            for d in [d for d in D if d[:6] == m]:
                while True:
                    if time.localtime().tm_hour in (6, 7, 8): print(kind, 'stop: morning hours', flush=True); return      # 早上留給每日流程
                    t = time.time()
                    try: r = rows(kind, d); bad = 0; n += 1
                    except Exception as e:
                        bad += 1; r = None; print(kind, d, 'FAILED', repr(e)[:120], flush=True)
                    time.sleep(max(.3, gap - (time.time() - t)))
                    if r is not None:
                        R += r; miss += [] if r else [d]; break
                    if bad >= 3:
                        waits += 1; bad = 0
                        if waits > 3: print(kind, 'STOP after repeated failures', flush=True); return
                        print(kind, 'waiting 10 minutes', flush=True); time.sleep(600)
                    else: time.sleep(20)
            pd.DataFrame(R, columns=COL[kind]).to_parquet(f)
            print(time.strftime('%H:%M:%S'), kind, m, len(R), 'rows', f'{(time.time() - t0) / max(n, 1):.2f}s/day', 'no data: ' + ','.join(miss) if miss else '', flush=True)
if __name__ == '__main__':
    os.chdir(ROOT + '/v22')
    T = [threading.Thread(target=run, args=([k for k in KINDS if k in ('mi', 'bft')], 2.2)), threading.Thread(target=run, args=([k for k in KINDS if k == 'otc'], 2.5))]
    [t.start() for t in T]; [t.join() for t in T]; print(time.strftime('%H:%M:%S'), 'END', flush=True)
