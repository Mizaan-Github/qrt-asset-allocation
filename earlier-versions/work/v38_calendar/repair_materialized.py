"""Correct omitted precomputed Korean holiday table without recomputing other markets."""
import ast,json,hashlib
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent
z=np.load(B/'calendars_current_2025.npz');d=z['dates'];f=z['open'].copy();old=f.copy()
tree=ast.parse((B/'sources/xkrx_holidays.py').read_text());holidays=[]
for node in tree.body:
 if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ['original_precomputed_krx_holidays','dumped_precomputed_krx_holidays','manually_added_holidays'] for t in node.targets):
  holidays+=ast.literal_eval(node.value.args[0])
k=(d>=np.datetime64('2023-01-01'))&(d<np.datetime64('2025-01-01'))
f[k,2]=((d[k].astype(int)+3)%7<5)&~np.isin(d[k],np.array(holidays,dtype='datetime64[D]'))
f[np.isin(d,np.array(['2025-03-20','2025-09-23'],dtype='datetime64[D]')),0]=False
p=B/'calendars_corrected_2025.npz'
np.savez_compressed(p,dates=d,open=f,names=z['names'],weekday=z['weekday'])
base=np.load(B/'calendars_krx.npz');n=len(base['dates']);diffs=np.argwhere(f[:n]!=base['open'])
r=dict(status='Fixed omitted dumped_precomputed_krx_holidays and Japan2025 equinoxes; previous current2025 file rejected',sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
 equinox_sources=['https://www.jpx.co.jp/english/news/2040/20250319-01.html','https://github.com/gerrymanoim/exchange_calendars/pull/431/files'],
 repaired_dates=list(map(str,d[(old!=f).any(1)])),historical_changes_vs_v456=[dict(date=str(d[i]),market=str(z['names'][g]),old_open=bool(base['open'][i,g]),new_open=bool(f[i,g])) for i,g in diffs])
p.with_suffix('.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
