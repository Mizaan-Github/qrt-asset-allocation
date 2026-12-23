"""Prepare v38 fixed calendar/observed-overlap candidate from X only.

The labels and public scores are never read. The CSV stays in the research
folder until the frozen validation and independent output audit are complete.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import csv,json,hashlib
import numpy as np
B=Path(__file__).resolve().parent;O=B/'candidate';O.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
basepath=Path('outputs/experimental/submission_qrt_v36_experimental.csv')
assert sha(basepath)=='416119e4ffc81b3ed4e35d81f4d3827c0ccb4eda035e2b84876b8482d0a8fbf6'
calpath=B/'calendars_corrected_2025.npz'
policy=dict(base='v36',empirical_priority='Keep frozen v31 lag13..19 when every shared-day cross-sectional correlation >0.7; allocation normalization from all X_test RET columns',
 fallback='For calendar lag>20 use source RET1; if unavailable preserve baseline',
 within_window='Read calendar lag1..20; fixed v36 transport at lag13..19, ridge nI, TRAIN allocation scaling',
 preserve='Existing fallback modes, missing allocations, nonfinite inputs, terminal date; no new successor search',
 calendar_sha256=sha(calpath),parameters_fixed=True,public_score_selection=False,
 status='Research candidate pending local validation and independent audit')
(O/'policy.json').write_text(json.dumps(policy,indent=2)+'\n')
z=np.load('work/v32_forensics/test_panels.npz');A=z['A'];R=A[:,:,:20];G=z['G'];M=np.isfinite(z['RID']);ids=list(z['dates']);alloc=list(z['alloc']);di={d:i for i,d in enumerate(ids)}
assert str(z['cols'][0])=='RET_1' and str(z['cols'][19])=='RET_20'
scale=np.nanstd(R,axis=(0,2));N=R/(scale[None,:,None]+1e-15)
tr=np.load(B/'hybrid_validation/train_scale.npz');assert list(tr['alloc'])==alloc;sd=tr['sd']
cal=np.load(calpath);D=cal['dates'];C=cal['open'].cumsum(0)
lookup={r['TS']:np.datetime64(r['calendar_date']) for r in csv.DictReader(open(B/'final_calendar/test_date_map.csv'))}
assert len(lookup)==120 and set(lookup)==set(ids)
ix={k:int(np.searchsorted(D,v)) for k,v in lookup.items()};assert all(D[ix[k]]==v for k,v in lookup.items())
with basepath.open() as f:rows=list(csv.DictReader(f))
base={int(r['ROW_ID']):int(r['prediction']) for r in rows};pred=base.copy();changes=[];blocks=[]
def corr(x,y):
 ok=np.isfinite(x)&np.isfinite(y);x=x[ok];y=y[ok]
 if len(x)<20:return float('nan')
 x=x-x.mean();y=y-y.mean();return float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)+1e-15))
for rule in json.load(open('work/v32_forensics/v31_frozen_rules.json')):
 if rule['mode']!='window':continue
 src,dst,g,L=rule['date'],rule['successor'],rule['group'],rule['lag'];i=di[src];j=di[dst]
 m=(G==g)&M[i]&M[j];ai=np.flatnonzero(m);lag=int(C[ix[dst],g-1]-C[ix[src],g-1]);assert lag>0
 co=[corr(N[i,m,k],N[j,m,k+L]) for k in range(20-L)] if 13<=L<=19 else []
 strong=len(co)>0 and all(np.isfinite(v) and v>.7 for v in co)
 rec=dict(date=src,successor=dst,group=g,v31_lag=L,calendar_lag=lag,common_rows=len(ai),empirical_min=min(co) if co else None,empirical_priority=strong,changed=0)
 if strong:
  rec['action']='preserve_observed_overlap';blocks.append(rec);continue
 if lag>20:
  values=R[i,m,0];rec['action']='outside_source_RET1'
 elif 1<=lag<=20:
  values=R[j,m,lag-1].copy();rec['action']='calendar_read'
  if 13<=lag<=19:
   u=(R[i,m].astype(np.float32)/sd[ai,None]).astype(float);v=(R[j,m].astype(np.float32)/sd[ai,None]).astype(float)
   if np.isfinite(u).all() and np.isfinite(v).all():
    U=u[:,:20-lag];V=v[:,lag:];r=v[:,lag-1];values=r+(U-V)@np.linalg.solve(V.T@V+len(ai)*np.eye(20-lag),V.T@r)
   else:
    rec['action']='nonfinite_transport_preserved';blocks.append(rec);continue
 else:raise AssertionError(lag)
 for a,p in zip(ai,values):
  rid=int(z['RID'][i,a])
  if not np.isfinite(p):continue
  pred[rid]=int(p>0)
  if pred[rid]!=base[rid]:
   rec['changed']+=1;changes.append(dict(ROW_ID=rid,date=src,successor=dst,group=g,old=base[rid],new=pred[rid],v31_lag=L,calendar_lag=lag,action=rec['action']))
 blocks.append(rec)
sample=list(csv.DictReader(open('data/sample_submission_SpGVFuH.csv')))
assert len(rows)==len(base)==len(sample)==31870 and [r['ROW_ID'] for r in rows]==[r['ROW_ID'] for r in sample]
assert set(pred)==set(base) and set(pred.values())<={0,1}
p=O/'candidate_v38.csv'
with p.open('w',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['ROW_ID','prediction']);w.writerows((r['ROW_ID'],pred[int(r['ROW_ID'])]) for r in rows)
summary=dict(status=policy['status'],rows=len(rows),changes=len(changes),positive=sum(pred.values()),sha256=sha(p),base_sha256=sha(basepath),
 by_action={a:dict(blocks=sum(r['action']==a for r in blocks),changes=sum(r['changed'] for r in blocks if r['action']==a)) for a in sorted({r['action'] for r in blocks})},
 input_sha256={str(p):sha(p) for p in [calpath,B/'final_calendar/test_date_map.csv',B/'hybrid_validation/train_scale.npz',Path('work/v32_forensics/v31_frozen_rules.json')]})
(O/'summary.json').write_text(json.dumps(summary,indent=2));(O/'changes.json').write_text(json.dumps(changes,indent=2));(O/'blocks.json').write_text(json.dumps(blocks,indent=2));print(json.dumps(summary,indent=2))
