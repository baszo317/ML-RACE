r"""asia22.py -- 日本、韓國個股的日線（Yahoo），存到 v22\ext\asia\<代號>.parquet"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys; sys.dont_write_bytecode = True; sys.path[:0] = [ROOT + '/race ver/race_std/research', ROOT + '/v22']
from concurrent.futures import ThreadPoolExecutor
import fetch_ext as FE
FE.EXT = ROOT + '/v22/ext'; FE.START = '2010-01-01'
AS = [f'{c}.KS' for c in '005930 000660 066570 373220 005380 005490 051910 011200 009540 105560 042700 009150 034220 011070'.split()] + [f'{c}.T' for c in '8035 6857 6981 6762 6758 7203 9101 9104 9107 5401 8306 4063 6920 6146 6594 6861 6954 5020 4062 6976 7735 9984 9202 9201'.split()] + ['^N225', '^KS11']
def one(s):
    f = f'ext/asia/{s.replace("^", "IDX_")}.parquet'
    if os.path.exists(f): return s, 'kept'
    try: d = FE.yahoo(s); os.makedirs('ext/asia', exist_ok=True); d.to_parquet(f); return s, f'{d.date.min()}..{d.date.max()} {len(d)}'
    except Exception as e: return s, 'FAILED ' + repr(e)[:80]
if __name__ == '__main__':
    os.chdir(ROOT + '/v22')
    with ThreadPoolExecutor(4) as p: r = list(p.map(one, AS)); print(len(r), 'series; failed:', [x for x in r if 'FAILED' in x[1]]); print('short history:', [x for x in r if x[1][:4] > '2010' and 'FAILED' not in x[1]])
