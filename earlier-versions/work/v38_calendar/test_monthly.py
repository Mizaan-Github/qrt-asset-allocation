"""X-only fixed 21-union-session hypothesis; first half selects, second checks."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from alignment import weekday, diagnostics

B = Path(__file__).resolve().parent
O = B/'test_monthly'; O.mkdir(exist_ok=True)
calendar_path = B/'calendars_krx.npz'
policy = dict(calendar=str(calendar_path), calendar_sha256=hashlib.sha256(calendar_path.read_bytes()).hexdigest(),
              mapping=['XTKS','XHKG','XKRX','XSHG'], step=21, fit_n=59,
              false_absence=.02, false_presence=.05, pulse_error=.15, pulse_weight=.20,
              phase=0, selection='First 59 dates only; subsequent 60 diagnostics never rerank',
              input='Raw test X; frozen v31 chronological path; no Y or submission predictions',
              availability='At least 20 allocations, SV1 observed in >90% of available rows')
(O/'policy.json').write_text(json.dumps(policy,indent=2))
X = pd.read_csv('data/X_test_1zTtEnD.csv',usecols=['TS','GROUP','SIGNED_VOLUME_1'])
X['TS'] = X.TS.replace({'DATE_2602':'DATE_2616'})
path = json.load(open('work/v32_forensics/v31_global_chronology.json'))['path']
count = X.groupby(['TS','GROUP']).size().unstack().reindex(path,columns=[1,2,3,4]).fillna(0).to_numpy()
sv = X.groupby(['TS','GROUP']).SIGNED_VOLUME_1.count().unstack().reindex(path,columns=[1,2,3,4]).fillna(0).to_numpy()
m = count>=20; e = ((sv/np.maximum(count,1)>.9)&m).any(axis=1)
z=np.load(calendar_path); keep=z['open'].any(axis=1); dates=z['dates'][keep]; flags=z['open'][keep]
step=policy['step']; n=len(m); cut=policy['fit_n']; nstarts=len(dates)-(n-1)*step
scores=np.zeros(nstarts)
for i in range(cut):
    ix=np.arange(nstarts)+step*i
    p=np.where(flags[ix],.02,.95)
    scores+=np.where(~m[i],np.log(p),np.log1p(-p)).sum(axis=1)
    correct=(weekday(dates[ix])==0)==e[i]
    scores+=.2*np.where(correct,np.log(.85),np.log(.15))
rank=np.argsort(scores)[::-1][:10]; result=[]
for st in rank:
    ix=int(st)+step*np.arange(n)
    result.append(dict(start=str(dates[st]),score=float(scores[st]),
      fit=diagnostics(m[:cut],e[:cut],flags[ix[:cut]],dates[ix[:cut]],np.ones(4,bool),0),
      check=diagnostics(m[cut:],e[cut:],flags[ix[cut:]],dates[ix[cut:]],np.ones(4,bool),0),
      dates=[str(x) for x in dates[ix]]))
out=dict(n=n,nstarts=nstarts,observed_closures=int((~m).sum()),pulses=int(e.sum()),candidates=result)
(O/'results.json').write_text(json.dumps(out,indent=2))
np.savez(O/'observations.npz',presence=m,pulse=e,ids=path,count=count,sv_count=sv)
print(json.dumps({**out,'candidates':[{k:v for k,v in r.items() if k!='dates'} for r in result[:3]]},indent=2))
