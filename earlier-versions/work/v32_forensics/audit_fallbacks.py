"""Inventory v31 fallbacks and scan for direct X-only alternate windows."""
import csv,json,warnings
from collections import Counter
from pathlib import Path
import numpy as np
warnings.filterwarnings('ignore')
OUT=Path('work/v32_forensics');z=np.load(OUT/'test_panels.npz');A=z['A'];G=z['G'];RID=z['RID'];ds=list(z['dates']);alloc=list(z['alloc']);di={d:i for i,d in enumerate(ds)};M=np.isfinite(A[:,:,0]);R=A[:,:,:20]
scale=np.nanstd(R,axis=(0,2));N=R/(scale[None,:,None]+1e-15)
rules=json.load(open(OUT/'v31_frozen_rules.json'));path=json.load(open(OUT/'v31_global_chronology.json'))['path'];canon=lambda d:'DATE_2616' if d=='DATE_2602' else d;position={d:k for k,d in enumerate(path)};global_next=dict(zip(path,path[1:]))
fallback=[];groups=[]
for r in rules:
 i,j,g=di[r['date']],di[r['successor']],r['group'];mask=(G==g)&M[i];missing=mask&(~M[j])
 if r['mode']=='momentum':missing=mask
 if not missing.any():continue
 pos=position[canon(r['date'])];future=[d for d in path[pos+1:] if M[di[d],G==g].any()]
 # DATE_2602 shares the fused node's position but supplies its group2 rows.
 if g==2 and position['DATE_2616']>pos and 'DATE_2602' not in future:future.append('DATE_2602');future.sort(key=lambda d:position[canon(d)])
 nxt=global_next.get(canon(r['date']));reason='terminal_date' if nxt is None else 'missing_group_in_successor' if r['mode']=='momentum' else 'missing_allocation_in_successor'
 info=dict(date=r['date'],group=g,rows=int(missing.sum()),reason=reason,global_successor=nxt,next_available_group_date=future[0] if future else None,next_available_snapshot_gap=position[canon(future[0])]-pos if future else None)
 groups.append(info)
 for a in np.flatnonzero(missing):fallback.append(dict(ROW_ID=int(RID[i,a]),TS=r['date'],ALLOCATION=alloc[a],GROUP=g,reason=reason,global_successor=nxt or '',next_available_group_date=info['next_available_group_date'] or '',next_available_snapshot_gap=info['next_available_snapshot_gap'] or ''))
fallback.sort(key=lambda r:r['ROW_ID'])
with (OUT/'v31_fallback_rows.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(fallback[0]),lineterminator='\n');w.writeheader();w.writerows(fallback)
json.dump(groups,open(OUT/'v31_fallback_groups.json','w'),indent=2)

# Descriptive overlap scan across all dates. These fixed thresholds are evidence
# screens, not calibrated model decisions; no CSV prediction is changed.
def corr(x,y):
 m=np.isfinite(x)&np.isfinite(y);x=x[m];y=y[m]
 if len(x)<20:return 0.
 x=x-x.mean();y=y-y.mean();return float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)+1e-15))
scan=[]
for r in groups:
 if r['reason']=='missing_allocation_in_successor':continue
 i,g=di[r['date']],r['group'];options=[]
 for j,dest in enumerate(ds):
  if j==i:continue
  m=(G==g)&M[i]&M[j]
  if m.sum()<30:continue
  for lag in range(13,20):
   cc=[corr(N[i,m,t],N[j,m,t+lag]) for t in range(20-lag)]
   options.append(dict(successor=dest,lag=lag,shared_days=20-lag,minimum=min(cc),mean=float(np.mean(cc)),correlations=cc,position_delta=position[canon(dest)]-position[canon(r['date'])]))
 options.sort(key=lambda o:o['mean'],reverse=True)
 strong=[o for o in options if o['shared_days']>=2 and o['minimum']>.8]
 futurestrong=[o for o in strong if o['position_delta']>0]
 scan.append({**r,'best_options':options[:5],'strong_multiple_shared_days':strong,'future_strong_multiple_shared_days':futurestrong})
json.dump(scan,open(OUT/'v31_fallback_overlap_scan.json','w'),indent=2)

clones=[]
for name in ['ALLOCATION_14','ALLOCATION_46']:
 a=alloc.index(name);options=[]
 for b in np.flatnonzero(G==G[a]):
  if a==b:continue
  m=np.isfinite(R[:,a])&np.isfinite(R[:,b]);n=int(m.sum());equal=int((R[:,a][m]==R[:,b][m]).sum())
  options.append(dict(allocation=alloc[b],common_values=n,exact_equal_values=equal,exact_fraction=equal/n if n else 0,available_at_DATE_2540=bool(M[di['DATE_2540'],b])))
 options.sort(key=lambda v:(v['exact_fraction'],v['common_values']),reverse=True);clones.append(dict(allocation=name,closest=options[:5]))
json.dump(clones,open(OUT/'v31_missing_allocation_clones.json','w'),indent=2)
summary=dict(total_fallback_rows=len(fallback),reasons=dict(Counter(r['reason'] for r in fallback)),group_count=len(groups),next_available_gap_counts=dict(Counter(str(r['next_available_snapshot_gap']) for r in groups)),strong_alternate_window_groups=sum(bool(r['strong_multiple_shared_days']) for r in scan),strong_future_alternate_window_groups=sum(bool(r['future_strong_multiple_shared_days']) for r in scan),scope='X-only, no targets and no changes to v31')
json.dump(summary,open(OUT/'v31_fallback_summary.json','w'),indent=2);print(json.dumps(summary,indent=2));print('STRONG',[(r['date'],r['group'],r['strong_multiple_shared_days']) for r in scan if r['strong_multiple_shared_days']]);print('CLONES',clones)
