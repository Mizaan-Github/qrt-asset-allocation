"""Bounded X-only date extension; reads no Y or prediction files."""
import json, hashlib, sys, csv
from pathlib import Path
import numpy as np

B=Path('work/v38_calendar'); OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(B))
from alignment import weekday, diagnostics

policy={
 'purpose':'X-only independent eligibility after fixed market identification',
 'mapping':[0,1,2,3], 'phase':0,
 'candidates':['final_c0_s0','final_c9_s0','final_c11_s0'],
 'selection':'Original stable segments >=70, not previously calendar-searched because fewer than six fit-half closures. No repaired chain.',
 'identification':'Only a unique exactly matching start on FIRST HALF is accepted; both presence and Monday SV1 pulse must be exact. All 1997-2025 starts searched, requiring room for whole segment.',
 'confirmation':'No second-half reranking: uniquely identified start must exactly match presence and pulses on second half.',
 'limits':'New X-only protocol relaxes six-closure screen after market assignment fixed; these are historically exposed data, not untouched target validation. c0_s0 shares chain with existing FINAL period.',
 'target_read':False, 'prediction_read':False,
}
for name,path in [('calendar',B/'calendars_corrected_2025.npz'),('segments',B/'confirmation/segments.npz')]:
 policy[name+'_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
(OUT/'policy.json').write_text(json.dumps(policy,indent=2))
C=np.load(B/'calendars_corrected_2025.npz'); Z=np.load(B/'confirmation/segments.npz')
results=[]; rows=[]
for key in policy['candidates']:
 m=Z[key+'_presence']; e=Z[key+'_pulse']; a=Z[key+'_active']; ids=Z[key+'_date_ids']; n=len(m); cut=n//2
 take=C['open'][:,a].any(1); dates=C['dates'][take]; p=C['open'][take]; wd=weekday(dates)
 starts=np.arange(len(dates)-n+1)
 for k in range(cut):
  keep=(p[starts+k][:,a]==m[k,a]).all(1)&((wd[starts+k]==0)==e[k])
  starts=starts[keep]
  if not len(starts):break
 out=dict(key=key,n=n,fit_n=cut,fit_closures=int((~m[:cut,a]).sum()),matching_first_half_starts=len(starts),candidate_dates=[str(dates[s]) for s in starts])
 if len(starts)==1:
  s=int(starts[0]);out['fit']=diagnostics(m[:cut],e[:cut],p[s:s+cut],dates[s:s+cut],a,0)
  out['check']=diagnostics(m[cut:],e[cut:],p[s+cut:s+n],dates[s+cut:s+n],a,0)
  out['accepted']=all(out['check'][k]==0 for k in ['closure_fn','closure_fp','pulse_fn','pulse_fp'])
  if out['accepted']:
   role,chain,_=key.split('_')
   rows.extend(dict(TS='DATE_%04d'%(int(i)+1),calendar_date=str(d),role=role,chain=chain[1:],selection='Fixed identity/Monday; unique exact first-half start; exact held-out half') for i,d in zip(ids,dates[s:s+n]))
 else:out['accepted']=False
 results.append(out)
(OUT/'results.json').write_text(json.dumps(results,indent=2))
with (OUT/'additional_date_map.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['TS','calendar_date','role','chain','selection']);w.writeheader();w.writerows(rows)
print(json.dumps(results,indent=2))
