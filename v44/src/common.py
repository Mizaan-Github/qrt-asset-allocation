"""Chargements communs. Les chemins se règlent par variables d'environnement :
QRT_DATA (dossier avec X_test, y_train, sample), QRT_ARCH (archive de départ décompressée), QRT_CACHE."""
import os, json, numpy as np, pandas as pd
DATA  = os.environ.get('QRT_DATA',  './donnees')
ARCH  = os.environ.get('QRT_ARCH',  './archive')
CACHE = os.environ.get('QRT_CACHE', './cache')
OUT   = os.environ.get('QRT_OUT',   './out')
RC = [f'RET_{k}' for k in range(1, 21)]

def find(pattern):
    import glob
    r = sorted(glob.glob(os.path.join(DATA, pattern)))
    assert r, pattern
    return r[0]

def load_xtest():
    x = pd.read_csv(find('*X_test*.csv'), usecols=['ROW_ID','TS','ALLOCATION','GROUP','MEDIAN_DAILY_TURNOVER']+RC)
    mp = pd.read_csv(f'{ARCH}/work/v38_calendar/final_calendar/test_date_map.csv')[['position','TS','calendar_date']]
    x = x.merge(mp, on='TS', validate='many_to_one')
    x['calendar_date'] = pd.to_datetime(x.calendar_date)
    return x.sort_values('ROW_ID').reset_index(drop=True), mp.sort_values('position').reset_index(drop=True)

def native_calendar(g):
    cal = np.load(f'{ARCH}/work/v38_calendar/calendars_corrected_2025.npz')
    return cal['dates'][cal['open'][:, g-1]]

def blocks():
    return json.load(open(f'{ARCH}/work/v38_calendar/candidate/blocks.json'))

def sub(path):
    d = pd.read_csv(path); return d.set_index('ROW_ID').prediction
