"""Extend through 2025; updated sources are parsed as data, never executed."""
import os,sys,ast,json,hashlib
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
B=Path(__file__).resolve().parent
sys.path.insert(0,str(B/'vendor'))
import exchange_calendars as ec
import pandas as pd
import numpy as np
def strings(path,name):
 tree=ast.parse(path.read_text())
 for node in tree.body:
  if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):
   return ast.literal_eval(node.value.args[0])
 raise ValueError(name)
names=['XTKS','XHKG','XKRX','XSHG'];d=pd.date_range('1997-01-01','2025-12-31');f=np.zeros((len(d),4),bool)
for k,n in enumerate(names):
 c=ec.get_calendar(n,start=str(d[0].date()),end=str(d[-1].date()))
 f[:,k]=d.isin(c.sessions)
base=f.copy()
sh=strings(B/'sources/exchange_calendar_xshg.py','precomputed_shanghai_holidays')
f[:,3]=(d.dayofweek<5)&~d.isin(pd.to_datetime(sh))
kr=strings(B/'sources/xkrx_holidays.py','original_precomputed_krx_holidays')
kr+=strings(B/'sources/xkrx_holidays.py','dumped_precomputed_krx_holidays')
k=(d>='2023-01-01')&(d<'2025-01-01')
f[k,2]=(d[k].dayofweek<5)&~d[k].isin(pd.to_datetime(kr))
extra=strings(B/'sources/xkrx_holidays.py','manually_added_holidays')
f[d.isin(pd.to_datetime(extra)),2]=False
f[d.isin(pd.to_datetime(['2023-09-01','2023-09-08'])),1]=False
f[d.isin(pd.to_datetime(['2025-03-20','2025-09-23'])),0]=False
p=B/'calendars_corrected_2025.npz'
np.savez_compressed(p,dates=d.to_numpy().astype('datetime64[D]'),open=f,names=names,weekday=d.dayofweek.to_numpy())
changes=[dict(date=str(d[i].date()),market=names[g],old_open=bool(base[i,g]),new_open=bool(f[i,g])) for i,g in zip(*np.where(base!=f))]
manifest=dict(library_base=ec.__version__,end='2025-12-31',source='https://github.com/gerrymanoim/exchange_calendars',
 sources={q.name:hashlib.sha256(q.read_bytes()).hexdigest() for q in (B/'sources').glob('*.py')},
 sha256=hashlib.sha256(p.read_bytes()).hexdigest(),changes=changes,
 notes='XSHG latest explicit table; XKRX latest2023/2024 table and adhoc closures, old regular rules2025; XHKG weather updates; XTKS old rules')
p.with_suffix('.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2))
