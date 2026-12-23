"""X-only evidence audit. No training or final targets are loaded."""
import json,hashlib,warnings
from collections import Counter
from pathlib import Path
import numpy as np
warnings.filterwarnings('ignore')
OUT=Path('work/v32_forensics');z=np.load(OUT/'test_panels.npz');A=z['A'];G=z['G'];ds=list(z['dates']);di={d:i for i,d in enumerate(ds)};M=np.isfinite(A[:,:,0]);R=A[:,:,:20]
scale=np.nanstd(R,axis=(0,2));N=R/(scale[None,:,None]+1e-15)
rules=json.load(open(OUT/'v31_frozen_rules.json'))
def correlation(x,y):
 m=np.isfinite(x)&np.isfinite(y);x=x[m];y=y[m]
 if len(x)<20:return None
 x=x-x.mean();y=y-y.mean();den=np.linalg.norm(x)*np.linalg.norm(y)
 return float(x@y/den) if den>0 else 0.
def overlap(i,j,g,k,data=N):
 mask=(G==g)&M[i]&M[j]
 return [correlation(data[i,mask,t],data[j,mask,t+k]) for t in range(20-k)]
records=[];counts=Counter();rows=Counter();contradictions=[]
for rule in rules:
 i,j,g,k=di[rule['date']],di[rule['successor']],rule['group'],rule['lag']
 counts['momentum' if rule['mode']=='momentum' else str(k)]+=1;rows['momentum' if rule['mode']=='momentum' else str(k)]+=rule['rows']
 if rule['mode']=='momentum':continue
 per={lag:overlap(i,j,g,lag) for lag in range(13,20)}
 raw=overlap(i,j,g,k,R) if k<20 else [];norm=per.get(k,[]);valid=[v for v in norm if v is not None]
 means={lag:float(np.mean([v for v in vs if v is not None])) for lag,vs in per.items() if any(v is not None for v in vs)}
 best=max(means,key=means.get);bestmean=means[best];bestmin=min(v for v in per[best] if v is not None);nextmean=max(v for lag,v in means.items() if lag!=best)
 reverse=overlap(j,i,g,k) if k<20 else []
 record={**rule,'common_rows':int(((G==g)&M[i]&M[j]).sum()),'overlap_days':20-k,'raw_correlations':raw,'normalized_correlations':norm,'mean_correlation':float(np.mean(valid)) if valid else None,'min_correlation':float(np.min(valid)) if valid else None,'reverse_mean':float(np.mean([v for v in reverse if v is not None])) if reverse else None,'best_observable_lag':best,'best_observable_mean':bestmean,'best_observable_min':bestmin,'next_observable_mean':nextmean,'all_lag_means':means}
 records.append(record)
 if k!=best and bestmin>.8 and bestmean-nextmean>.4:contradictions.append(record)
json.dump(records,open(OUT/'v31_overlap_evidence.json','w'),indent=2)
json.dump(contradictions,open(OUT/'v31_strong_lag_conflicts.json','w'),indent=2)
readable=[r for r in records if r['overlap_days']>0];zero=[r for r in records if r['overlap_days']==0]
summary=dict(used_data='Only the provided X_test and inferred v31 frozen rules',lag_group_counts=dict(counts),lag_rows=dict(rows),overlap_groups=len(readable),overlap_rows=sum(r['common_rows'] for r in readable),no_overlap_groups=len(zero),no_overlap_rows=sum(r['common_rows'] for r in zero),missing_destination_rows=sum(r['rows']-r['common_rows'] for r in records),observable_evidence={})
for threshold in [.5,.7,.8,.9]:
 q=[r for r in readable if r['min_correlation'] is not None and r['min_correlation']>threshold]
 summary['observable_evidence'][str(threshold)]=dict(groups=len(q),rows=sum(r['common_rows'] for r in q),description='All shared-day cross-sectional correlations exceed threshold after X-only allocation scaling; descriptive, not a calibrated correctness probability.')
summary['best_observable_lag_agrees']=sum(r['best_observable_lag']==r['lag'] for r in readable)
summary['forward_stronger_than_reverse']=sum(r['mean_correlation']>r['reverse_mean'] for r in readable)
summary['strong_lag_conflicts']=len(contradictions)
json.dump(summary,open(OUT/'v31_overlap_summary.json','w'),indent=2)
print(json.dumps(summary,indent=2))
print('CONFLICTS',[(r['date'],r['group'],r['successor'],r['lag'],r['best_observable_lag'],r['best_observable_mean']) for r in contradictions])
print('LOWEST_SHARED',[(r['date'],r['group'],r['lag'],round(r['mean_correlation'],3),r['best_observable_lag']) for r in sorted(readable,key=lambda r:r['mean_correlation'])[:15]])
