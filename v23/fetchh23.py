r"""fetchh23.py -- 2014 到 2019 年的當沖和借券賣出（FinMind，每支股票一次；Top100 先抓，再抓額外的 287 支）-> ext\dayt_h、ext\sbl_h
已經有的不重抓；token 只從環境變數讀、不印出來；每 6.2 秒一次（每小時不超過 580 次）；早上 07:00 到 08:59 停止"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, time, json; sys.dont_write_bytecode = True; sys.path.insert(0, ROOT + '/race ver/race_std/research')
import fetch_ext as FE, pandas as pd
os.chdir(ROOT + '/v23'); FE.EXT = ROOT + '/v23/ext'; tok = os.environ.get('FINMIND_TOKEN', '').strip(); assert tok
ids = [str(s) for s in json.load(open(ROOT + '/data/info.json'))['Top100@Y']] + pd.read_csv('ext_ids.csv', dtype=str).stock_id.tolist()
jobs = [(g, ds, s) for s in ids for g, ds in (('dayt_h', 'TaiwanStockDayTrading'), ('sbl_h', 'TaiwanDailyShortSaleBalances')) if not os.path.exists(f'ext/{g}/{s}.parquet')]; print(len(jobs), 'files to fetch', flush=True); ok = bad = 0
for g, ds, s in jobs:
    if time.localtime().tm_hour in (7, 8): print('stop: morning hours', flush=True); break
    t = time.time()
    for k in range(4):
        try:
            d = pd.DataFrame(FE.finmind({'dataset': ds, 'data_id': s, 'start_date': '2014-01-01', 'end_date': '2019-12-31'}, tok)); os.makedirs(f'ext/{g}', exist_ok=True); d.to_parquet(f'ext/{g}/{s}.parquet.tmp'); os.replace(f'ext/{g}/{s}.parquet.tmp', f'ext/{g}/{s}.parquet'); ok += 1; break
        except Exception as e: print(time.strftime('%H:%M:%S'), g, s, 'FAILED', str(e).replace(tok, '***')[:120], flush=True); time.sleep(300 if k else 30)
    else: bad += 1
    if (ok + bad) % 50 == 0: print(time.strftime('%H:%M:%S'), ok, 'ok', bad, 'failed', flush=True)
    time.sleep(max(0, 6.2 - (time.time() - t)))
print(time.strftime('%H:%M:%S'), 'END ok', ok, 'failed', bad, flush=True)
