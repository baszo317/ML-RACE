r"""fetchx23.py -- 額外股票的當沖和借券賣出（FinMind，每支一次）-> ext\dayt、ext\sbl；已經有的不重抓；token 只從環境變數讀、不印出來；早上 07:00 到 08:59 停止"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, time, threading, queue; sys.dont_write_bytecode = True; sys.path.insert(0, ROOT + '/race ver/race_std/research')
import fetch_ext as FE, pandas as pd
os.chdir(ROOT + '/v23'); FE.EXT = ROOT + '/v23/ext'; tok = os.environ.get('FINMIND_TOKEN', '').strip(); assert tok; ids = pd.read_csv('ext_ids.csv', dtype=str).stock_id.tolist()
SETS = dict(dayt='TaiwanStockDayTrading', sbl='TaiwanDailyShortSaleBalances'); jobs = [(g, ds, s) for g, ds in SETS.items() for s in ids if not os.path.exists(f'ext/{g}/{s}.parquet')]; print(len(jobs), 'files to fetch', flush=True)
q = queue.Queue(); [q.put(j) for j in jobs]; lock = threading.Lock(); done = [0, 0]; t0 = time.time()


def work():
    while True:
        try: g, ds, s = q.get_nowait()
        except queue.Empty: return
        if time.localtime().tm_hour in (7, 8): print('stop: morning hours', flush=True); return
        try:
            d = pd.DataFrame(FE.finmind({'dataset': ds, 'data_id': s, 'start_date': '2019-06-01', 'end_date': '2026-07-31'}, tok)); os.makedirs(f'ext/{g}', exist_ok=True); d.to_parquet(f'ext/{g}/{s}.parquet.tmp'); os.replace(f'ext/{g}/{s}.parquet.tmp', f'ext/{g}/{s}.parquet'); k = 0
        except Exception as e: k = 1; print(g, s, 'FAILED', str(e).replace(tok, '***')[:120], flush=True)
        with lock:
            done[k] += 1
            if sum(done) % 50 == 0: print(time.strftime('%H:%M:%S'), done, f'{time.time() - t0:.0f}s', flush=True)


T = [threading.Thread(target=work) for _ in range(2)]; [t.start() for t in T]; [t.join() for t in T]; print(time.strftime('%H:%M:%S'), 'END ok', done[0], 'failed', done[1], flush=True)
