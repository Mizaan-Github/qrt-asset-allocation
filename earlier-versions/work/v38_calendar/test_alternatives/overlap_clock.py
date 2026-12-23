"""X-only native session intervals from strong frozen overlap evidence; prefix only search."""
import sys,json
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parents[1];O=Path(__file__).resolve().parent
sys.path.insert(0,str(B));from alignment import weekday
cp=Path(sys.argv[1]) if len(sys.argv)>1 else B/'calendars_krx.npz';z=np.load(cp)
x=np.load(B/'test_monthly/observations.npz');ids=list(x['ids']); m=x['presence'];e=x['pulse'];cut=59
edges=json.load(open('work/v32_forensics/v31_overlap_evidence.json'))
constraints=[]
for q in edges:
 if q['mode']!='window' or q['min_correlation'] is None or q['min_correlation']<.7:continue
 a=q['date'].replace('2602','2616');b=q['successor'].replace('2602','2616')
 ia=ids.index(a);ib=ids.index(b)
 if ib>=cut:continue
 constraints.append((ia,ib,q['group']-1,q['lag'],q['overlap_days'],q['min_correlation']))
F=z['open'];C=F.cumsum(0);dates=z['dates'];wd=weekday(dates)
outs=[]
for clock,mask in [('union',F.any(1)),('weekday',wd<5)]:
 ci=np.where(mask)[0]; ns=len(ci)-21*(cut-1); starts=np.arange(ns);ll=np.zeros(ns); exact=np.zeros(ns,int);err=np.zeros(ns)
 for i in range(cut):
  ix=ci[starts+21*i];p=np.where(F[ix],.02,.95)
  ll+=np.where(~m[i],np.log(p),np.log1p(-p)).sum(1)+.2*np.where((wd[ix]==0)==e[i],np.log(.85),np.log(.15))
 for ia,ib,g,lag,n,co in constraints:
  pred=C[ci[starts+21*ib],g]-C[ci[starts+21*ia],g]
  exact+=pred==lag;err+=np.minimum(np.abs(pred-lag),10)*n
 # Rank primarily independent X overlap discrepancy; LL tie-break only.
 rank=np.lexsort((-ll,err))[:10]
 rows=[]
 for st in rank:
  rows.append(dict(start=str(dates[ci[st]]),overlap_absolute_error=float(err[st]),exact=int(exact[st]),n=len(constraints),ll=float(ll[st])))
 outs.append(dict(clock=clock,candidates=rows))
print(json.dumps(outs,indent=2));(O/'overlap_clock_results.json').write_text(json.dumps(dict(policy={'cut':cut,'step':21,'X_only':True,'correlation_min':.7,'selection':'weighted absolute discrepancy in native lag; LL tie break','no_heldout':'calendar currently ends2024; rank uses first59 only'},constraints=constraints,results=outs),indent=2))
