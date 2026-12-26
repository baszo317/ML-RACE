r"""map22.py -- 個股期貨代號對到股票代號（用名稱對），寫 v22/ext/ssf_map.csv；fetch22.py ssf 和 raw22.py 會用"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, json; sys.dont_write_bytecode = True
import pandas as pd
ids = [str(s) for s in json.load(open(ROOT + '/data/info.json', encoding='utf-8'))['Top100@Y']]
info = pd.read_csv(ROOT + '/race ver/race_std/ext/finmind/TaiwanStockInfo.csv', dtype=str); nm = info[info.stock_id.isin(ids)].drop_duplicates('stock_id', keep='last').set_index('stock_id').stock_name
os.chdir(ROOT + '/v22'); os.makedirs('ext', exist_ok=True)
if not os.path.exists('ext/futopt_info.csv'):      # FinMind 的期貨、選擇權代號表
    sys.path.insert(0, ROOT + '/race ver/race_std/research'); import fetch_ext as FE
    pd.DataFrame(FE.finmind({'dataset': 'TaiwanFutOptDailyInfo'}, os.environ.get('FINMIND_TOKEN', '').strip())).to_csv('ext/futopt_info.csv', index=False, encoding='utf-8')
f = pd.read_csv('ext/futopt_info.csv', dtype=str); f = f[f.type == 'TaiwanFuturesDaily'].copy()
f['stock'] = f.name.str.replace('期貨', '', regex=False).str.replace('*', '', regex=False).str.replace('-KY', '', regex=False).str.replace('KY', '', regex=False).str.strip()
key = {v.replace('*', '').replace('-KY', '').replace('KY', '').strip(): k for k, v in nm.items()}
f['stock_id'] = f.stock.map(key); m = f[f.stock_id.notna()].copy(); m['mini'] = m.stock.str.contains('小型')
print('stocks', len(ids), 'mapped', m.stock_id.nunique()); print('not mapped:', {k: nm.get(k) for k in ids if k not in set(m.stock_id)})
m.to_csv('ext/ssf_map.csv', index=False, encoding='utf-8')
