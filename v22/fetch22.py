r"""fetch22.py -- 下載 v22 用的新資料到 v22\ext\<dataset>\<代號>.parquet（只寫這個資料夾；已經有的不重抓；token 只從環境變數讀、不印出來）
python fetch22.py <組名> ...   組名：ssf inst per hold price rev lend susp marg sbl dayt"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, json, time, threading, queue; sys.dont_write_bytecode = True; sys.path.insert(0, ROOT + '/race ver/race_std/research')
import fetch_ext as FE, pandas as pd, urllib.request
os.chdir(ROOT + '/v22'); FE.EXT = ROOT + '/v22/ext'; tok = os.environ.get('FINMIND_TOKEN', '').strip(); assert tok
ids = [str(s) for s in json.load(open(ROOT + '/data/info.json', encoding='utf-8'))['Top100@Y']]
SETS = dict(inst='TaiwanStockInstitutionalInvestorsBuySell', per='TaiwanStockPER', hold='TaiwanStockShareholding', price='TaiwanStockPrice', rev='TaiwanStockMonthRevenue',
            lend='TaiwanStockSecuritiesLending', susp='TaiwanStockMarginShortSaleSuspension', marg='TaiwanStockMarginPurchaseShortSale', sbl='TaiwanDailyShortSaleBalances', dayt='TaiwanStockDayTrading')
def used():
    try:
        r = urllib.request.Request('https://api.web.finmindtrade.com/v2/user_info', headers={'Authorization': 'Bearer ' + tok, 'User-Agent': 'Mozilla/5.0'})
        return json.loads(urllib.request.urlopen(r, timeout=30).read()).get('user_count', 0)
    except Exception: return None
jobs = []
for g in sys.argv[1:]:
    if g == 'ssf':
        m = pd.read_csv('ext/ssf_map.csv', dtype=str); m = m[m.code.str.endswith('F')].drop_duplicates('stock_id')
        jobs += [('ssf', 'TaiwanFuturesDaily', c, s) for c, s in zip(m.code, m.stock_id)]
    else: jobs += [(g, SETS[g], s, s) for s in ids]
jobs = [j for j in jobs if not os.path.exists(f'ext/{j[0]}/{j[3]}.parquet')]; print(len(jobs), 'files to fetch', flush=True)
q = queue.Queue(); [q.put(j) for j in jobs]; lock = threading.Lock(); done = [0, 0]; t0 = time.time()
def work():
    while True:
        try: g, ds, i, s = q.get_nowait()
        except queue.Empty: return
        if time.localtime().tm_hour in (7, 8): print('stop: morning hours', flush=True); return   # 早上留給每日流程
        try:
            d = pd.DataFrame(FE.finmind({'dataset': ds, 'data_id': i, 'start_date': '2010-01-01'}, tok))
            os.makedirs(f'ext/{g}', exist_ok=True); d.to_parquet(f'ext/{g}/{s}.parquet.tmp'); os.replace(f'ext/{g}/{s}.parquet.tmp', f'ext/{g}/{s}.parquet')
            with lock: done[0] += 1
        except Exception as e:
            with lock: done[1] += 1
            print(g, s, 'FAILED', str(e).replace(tok, '***')[:120], flush=True)
        with lock:
            n = sum(done)
            if n % 50 == 0: print(time.strftime('%H:%M:%S'), n, 'done', done[1], 'failed', 'quota used', used(), flush=True)
T = [threading.Thread(target=work) for _ in range(3)]; [t.start() for t in T]; [t.join() for t in T]
print(time.strftime('%H:%M:%S'), 'END ok', done[0], 'failed', done[1], f'{time.time() - t0:.0f}s', 'quota used', used(), flush=True)
