"""
ens_lib.py -- base table: comp_features (67 features) + features_extra (ranks, calendar, ex-dividend flags, residual return).
Everything uses information published before 09:00 of the day of the row.
"""
import os, sys, json
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
TF_DIR = os.path.join(ROOT, 'transformer')
for p in (HERE, TF_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)
from comp_features import build_comp_features
import features_extra as fe

DATA = os.path.join(ROOT, 'data')
TRAIN_START = pd.Timestamp('2020-03-02')

def feature_sets():
    B = json.load(open(os.path.join(TF_DIR, 'final_feature_lists.json')))['B_competition_only']
    return {'B': B, 'B+XR': B + fe.XR, 'B+CAL': B + fe.CAL + fe.EXDIV, 'B+ALL': B + fe.XR + fe.CAL + fe.EXDIV + fe.MKT_EXTRA}

def build_panel(data_dir=DATA, pred_dates=()):
    P = build_comp_features(data_dir, pred_dates)
    return fe.add_all(P, data_dir)
