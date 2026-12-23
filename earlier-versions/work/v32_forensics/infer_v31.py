"""Infer deterministic return-window reads from the supplied prediction CSV."""
import json,csv,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
OUT=Path('work/v32_forensics')
X=pd.read_csv('data/X_test_1zTtEnD.csv')
pred=pd.read_csv('data/submission_qrt_v31.csv')
v29=pd.read_csv('outputs/submission_qrt_v29_volumes.csv')
sample=pd.read_csv('data/sample_submission_SpGVFuH.csv')
assert list(pred.columns)==['ROW_ID','prediction']
assert len(pred)==len(X)==31870 and pred.ROW_ID.is_unique
assert pred.ROW_ID.tolist()==X.ROW_ID.tolist()==sample.ROW_ID.tolist()==v29.ROW_ID.tolist()
assert set(pred.prediction)=={0,1}
dates=sorted(X.TS.unique());alloc=sorted(X.ALLOCATION.unique());di={d:i for i,d in enumerate(dates)};ai={a:i for i,a in enumerate(alloc)}
cols=[f'RET_{i}' for i in range(1,21)]+[f'SIGNED_VOLUME_{i}' for i in range(1,21)]+['MEDIAN_DAILY_TURNOVER','GROUP']
A=np.full((len(dates),len(alloc),len(cols)),np.nan);P=np.full(A.shape[:2],np.nan);Q=P.copy();RID=P.copy()
for r,p,q in zip(X.itertuples(index=False),pred.prediction,v29.prediction):
 d=di[r.TS];a=ai[r.ALLOCATION]
 A[d,a]=[getattr(r,c) for c in cols];P[d,a]=p;Q[d,a]=q;RID[d,a]=r.ROW_ID
G=np.nanmedian(A[:,:,41],axis=0).astype(int);M=np.isfinite(A[:,:,0]);changes=[];reads=[];summary={}
for i,d in enumerate(dates):
 for g in range(1,5):
  mask=M[i]&(G==g);n=int(mask.sum())
  if not n:continue
  changed=int((P[i,mask]!=Q[i,mask]).sum());changes.append(dict(date=d,group=g,rows=n,changed=changed))
  options=[]
  for j,dest in enumerate(dates):
   mm=mask&M[j]
   if mm.sum()<n*.9:continue
   bits=A[j,mm,:20]>0;hits=(bits==P[i,mm,None]).sum(0)
   for k,h in enumerate(hits):options.append((int(h),int(mm.sum()),j,k+1))
  options.sort(key=lambda t:(t[0]/t[1],t[1]),reverse=True)
  best=options[0];exact=[r for r in options if r[0]==r[1] and r[1]==n]
  own_momentum=int(((A[i,mask,0]>0)==P[i,mask]).sum())
  reads.append(dict(date=d,group=g,rows=n,changed_vs_v29=changed,best_successor=dates[best[2]],best_lag=best[3],best_hits=best[0],best_common=best[1],exact_candidates=[dict(successor=dates[j],lag=k) for h,nm,j,k in exact],momentum_hits=own_momentum,top_candidates=[dict(successor=dates[j],lag=k,hits=h,common=nm) for h,nm,j,k in options[:5]]))
json.dump(reads,open(OUT/'v31_inferred_reads.json','w'),indent=2)
json.dump(changes,open(OUT/'v31_changes_by_date_group.json','w'),indent=2)
summary=dict(rows=len(pred),positives=int(pred.prediction.sum()),v29_positives=int(v29.prediction.sum()),changed_vs_v29=int((pred.prediction!=v29.prediction).sum()),groups=len(reads),exact_unique_groups=sum(len(r['exact_candidates'])==1 for r in reads),exact_any_groups=sum(bool(r['exact_candidates']) for r in reads),exact_covered_rows=sum(r['rows'] for r in reads if r['exact_candidates']),momentum_groups=sum(r['momentum_hits']==r['rows'] for r in reads),sha256=hashlib.sha256(Path('data/submission_qrt_v31.csv').read_bytes()).hexdigest())
summary['by_group']={g:dict(rows=sum(r['rows'] for r in reads if r['group']==g),changed=sum(r['changed_vs_v29'] for r in reads if r['group']==g),exact_groups=sum(bool(r['exact_candidates']) for r in reads if r['group']==g)) for g in range(1,5)}
json.dump(summary,open(OUT/'v31_summary.json','w'),indent=2)
np.savez(OUT/'test_panels.npz',A=A,P=P,Q=Q,RID=RID,G=G,dates=dates,alloc=alloc,cols=cols)
print(json.dumps(summary,indent=2))
print('NONEXACT',[(r['date'],r['group'],r['rows'],r['best_hits'],r['best_successor'],r['best_lag']) for r in reads if not r['exact_candidates']])
print('SPLIT',[(r['date'],r['group'],r['exact_candidates']) for r in reads if r['date'] in ['DATE_2602','DATE_2616','DATE_2639']])
