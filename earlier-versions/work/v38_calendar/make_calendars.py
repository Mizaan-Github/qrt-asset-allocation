"""Materialize public exchange-session calendars; no challenge data is read."""
import os,sys,json,hashlib
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,'work/v38_calendar/vendor')
from pathlib import Path
import exchange_calendars as ec
import pandas as pd
import numpy as np

names=['XTKS','XHKG','XKRX','XSHG']
out=Path('work/v38_calendar');end=sys.argv[1] if len(sys.argv)>1 else '2024-12-31'
dates=pd.date_range('1997-01-01',end,freq='D');m=np.zeros((len(dates),4),bool)
for k,n in enumerate(names):
    c=ec.get_calendar(n,start='1997-01-01',end=end)
    m[:,k]=dates.isin(c.sessions)
    print(n,len(c.sessions),c.first_session,c.last_session,flush=True)
p=out/('calendars_krx.npz' if end=='2024-12-31' else 'calendars_krx_2025.npz')
np.savez_compressed(p,dates=dates.to_numpy().astype('datetime64[D]'),open=m,names=names,weekday=dates.dayofweek.to_numpy())
p.with_suffix('.json').write_text(json.dumps(dict(library='exchange_calendars',version=ec.__version__,
    start='1997-01-01',end=end,markets=names,source='https://github.com/gerrymanoim/exchange_calendars',
    sha256=hashlib.sha256(p.read_bytes()).hexdigest(),purpose='Session calendars only, no prices or labels',
    hypothesis='XKRX added after X-only closure mismatch diagnosis; exploratory, not a prespecified confirmation'),indent=2)+'\n')
