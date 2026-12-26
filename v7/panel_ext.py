"""
panel_ext.py -- industry group and point-in-time universe of the extra stocks (v23): in year Y a stock is used only if its
market cap at the last trading day of Y-1 ranks <= top_n among the public stocks.
"""
import os
import pandas as pd
import ext_data as X

FIN = {'金融保險業'}; SEMI = {'半導體業'}
ELEC = {'電子零組件業', '電腦及週邊設備業', '光電業', '通信網路業', '電子通路業', '資訊服務業', '其他電子業'}

def group_of(cat):
    return 0 if cat in FIN else 1 if cat in SEMI else 2 if cat in ELEC else 3

def universe(top_n=300, years=range(2020, 2027)):
    """{year: set of extra stock ids} -- market-cap rank at the last trading day of year-1 among the public stocks"""
    ids = X.available_ids(); caps = {}
    for sid in ids:
        p = pd.read_parquet(os.path.join(X.RAW, 'TaiwanStockPrice', f'{sid}.parquet'))
        s = pd.read_parquet(os.path.join(X.RAW, 'TaiwanStockShareholding', f'{sid}.parquet'))
        if not len(p) or not len(s) or 'NumberOfSharesIssued' not in s or 'close' not in p:
            continue
        p, s = p[['date', 'close']], s[['date', 'NumberOfSharesIssued']]
        x = p.merge(s, on='date'); x['date'] = pd.to_datetime(x.date); x['cap'] = x.close * x.NumberOfSharesIssued
        caps[sid] = x.set_index('date').cap
    C = pd.DataFrame(caps)
    out = {}
    for y in years:
        row = C[C.index < pd.Timestamp(f'{y}-01-01')].ffill().iloc[-1]
        out[y] = set(row.rank(ascending=False).loc[lambda r: r <= top_n].index)
    return out
