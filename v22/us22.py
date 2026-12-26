r"""us22.py -- 美股個股、產業 ETF、ADR 的日線（Yahoo，公開資料），存到 v22\ext\us\<代號>.parquet"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys; sys.dont_write_bytecode = True; sys.path.insert(0, ROOT + '/race ver/race_std/research')
from concurrent.futures import ThreadPoolExecutor
import fetch_ext as FE
FE.EXT = ROOT + '/v22/ext'; FE.START = '2010-01-01'
US = 'NVDA AAPL AMD AVGO MU INTC QCOM MRVL TSLA MSFT GOOGL AMZN META DELL HPQ SMCI AMAT LRCX KLAC ASML TXN ON GLW COHR LITE CSCO ANET NKE LULU XOM CVX DOW LYB NUE CLF FCX CAT GE ETN VRT DAL UAL ZIM MATX FDX UPS JPM GS BAC WMT COST PG KO F GM TSM UMC ASX SPY SOXX XLK XLF XLE XLB XLU IWM EEM EWT TLT UUP GLD USO'.split()
def one(s):
    f = f'ext/us/{s}.parquet'
    if os.path.exists(f): return s, 'kept'
    try: d = FE.yahoo(s); os.makedirs('ext/us', exist_ok=True); d.to_parquet(f); return s, f'{d.date.min()}..{d.date.max()} {len(d)}'
    except Exception as e: return s, 'FAILED ' + repr(e)[:80]
if __name__ == '__main__':
    os.chdir(ROOT + '/v22')
    with ThreadPoolExecutor(4) as p:
        r = list(p.map(one, US)); print(len(r), 'series', [x for x in r if 'FAILED' in x[1]]); print([x for x in r if x[1][:4] > '2010' and 'FAILED' not in x[1]][:30])
