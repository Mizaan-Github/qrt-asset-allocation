"""Exploratory fixed 21-step clock comparison, with disjoint sequence checks."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json
from pathlib import Path
import numpy as np
from alignment import weekday,diagnostics
B=Path(__file__).resolve().parent
O=B/'test_fixed_clocks';O.mkdir(exist_ok=True)
policy={'step':21,'clocks':['weekdays','XNYS'],'cut':59,'phase':0,
 'selection':'Rank on prefix only, never on check half','overlap_diagnostic':'All shared-day correlations >0.8; no target data',
 'scores':'Same presence and SV errors as test_monthly; overlap used only as diagnostic'}
(O/'policy.json').write_text(json.dumps(policy,indent=2))
z=np.load(B/'calendars_krx.npz');old=np.load(B/'calendars.npz');x=np.load(B/'test_monthly/observations.npz')
m=x['presence'];e=x['pulse'];ids=x['ids'].tolist(); n=len(e);cut=59; ev=json.load(open('work/v32_forensics/v31_overlap_evidence.json'))
edges=[]
for r in ev:
 if r['min_correlation'] is not None and r['min_correlation']>.8:
  a=ids.index(r['date'].replace('DATE_2602','DATE_2616'));b=ids.index(r['successor'].replace('DATE_2602','DATE_2616'))
  edges.append((a,b,r['group']-1,r['lag']))
out=[]
for clock in policy['clocks']:
 mask=(weekday(z['dates'])<5) if clock=='weekdays' else old['open'][:,2]
 dates=z['dates'][mask];flags=z['open'][mask];cum=np.cumsum(z['open'],axis=0)[mask]
 ns=len(dates)-21*(n-1);starts=np.arange(ns);scores=np.zeros(ns)
 for i in range(cut):
  ix=starts+21*i;p=np.where(flags[ix],.02,.95)
  scores+=np.where(~m[i],np.log(p),np.log1p(-p)).sum(1)
  scores+=.2*np.where((weekday(dates[ix])==0)==e[i],np.log(.85),np.log(.15))
 candidates=[]
 for st in np.argsort(scores)[::-1][:5]:
  ix=int(st)+21*np.arange(n);d=dates[ix];f=flags[ix];c=cum[ix]
  diag=[]
  for label,keep in [('fit',lambda a,b:b<cut),('check',lambda a,b:a>=cut)]:
   observations=[(int(c[b,g]-c[a,g]),lag) for a,b,g,lag in edges if keep(a,b)]
   diag.append(dict(partition=label,n=len(observations),exact=sum(a==b for a,b in observations),pairs=observations))
  candidates.append(dict(start=str(d[0]),end=str(d[-1]),score=float(scores[st]),
   fit=diagnostics(m[:cut],e[:cut],f[:cut],d[:cut],np.ones(4,bool),0),
   check=diagnostics(m[cut:],e[cut:],f[cut:],d[cut:],np.ones(4,bool),0),overlap=diag,dates=list(map(str,d))))
 out.append(dict(clock=clock,candidates=candidates))
(O/'results.json').write_text(json.dumps(out,indent=2))
for r in out:
 c=r['candidates'][0]
 print(r['clock'],json.dumps({k:v for k,v in c.items() if k not in ['dates','overlap']}),[(d['partition'],d['n'],d['exact']) for d in c['overlap']])
