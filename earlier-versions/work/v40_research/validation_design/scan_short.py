"""Bounded X-only map scan, never reads target files or model predictions."""
import sys,json,pickle,hashlib,csv
from pathlib import Path
import numpy as np
B=Path('work/v38_calendar'); O=Path(__file__).resolve().parent
sys.path.insert(0,str(B));from alignment import stable_segments,weekday,diagnostics
P=Path('work/v37_protocol/x_only_partitions_and_legacy_audit.json')
policy={'purpose':'Try additional fixed-calendar validation periods, without labels', 'role_selection':['dev','final'], 'chain_selection':'Entire chain in pre-existing safe role; stable segment length 40 through 69 inclusive; all qualifying segments included', 'identity_mapping':[0,1,2,3], 'pulse_phase':0, 'onset_sessions':10, 'fit':'First floor(n/2) sessions: unique exact start among all calendar starts allowing whole segment', 'confirmation':'All second half presence and pulse bits exact; no reranking, boundary repair, phase search, or Y', 'calendar_sha256':hashlib.sha256((B/'calendars_corrected_2025.npz').read_bytes()).hexdigest(), 'parts_sha256':hashlib.sha256(P.read_bytes()).hexdigest(), 'limitation':'Relaxed min70 screen is declared protocol change; this does not make old targets historically untouched.'}
(O/'short_policy.json').write_text(json.dumps(policy,indent=2))
x=np.load(B/'confirmation/x_only_presence_pulse.npz');C=np.load(B/'calendars_corrected_2025.npz');parts=json.loads(P.read_text())['roles'];chains=pickle.load(open('work/v25/refined.pkl','rb'))['chains']
rows=[];out=[];arrays={}
for role in policy['role_selection']:
 safe=set(parts[role]['safe_date_indices'])
 for ci,chain in enumerate(chains):
  ids=np.asarray(chain,dtype=int)-1
  if not set(ids).issubset(safe): continue
  for si,seg in enumerate(stable_segments(x['presence'][ids],x['pulse'][ids],date_ids=ids,min_length=40)):
   key=f'{role}_c{ci}_s{si}'; n=len(seg['pulse'])
   if n>=70:continue
   for k in ['presence','pulse','active','date_ids']:arrays[key+'_'+k]=seg[k]
   m,e,a=(seg[k] for k in ['presence','pulse','active']);cut=n//2
   take=C['open'][:,a].any(1);dates=C['dates'][take];pred=C['open'][take];wd=weekday(dates);starts=np.arange(len(dates)-n+1)
   for k in range(cut):
    starts=starts[(pred[starts+k][:,a]==m[k,a]).all(1)&((wd[starts+k]==0)==e[k])]
    if not len(starts):break
   r={'key':key,'role':role,'chain':ci,'n':n,'fit_n':cut,'fit_closures':int((~m[:cut,a]).sum()),'first_half_starts':len(starts),'candidate_dates':[str(dates[s]) for s in starts], 'accepted':False}
   if len(starts)==1:
    s=int(starts[0]);r['fit']=diagnostics(m[:cut],e[:cut],pred[s:s+cut],dates[s:s+cut],a,0);r['check']=diagnostics(m[cut:],e[cut:],pred[s+cut:s+n],dates[s+cut:s+n],a,0)
    r['accepted']=all(r['check'][k]==0 for k in ['closure_fn','closure_fp','pulse_fn','pulse_fp'])
    if r['accepted']:
     rows.extend({'TS':f'DATE_{int(d)+1:04d}','calendar_date':str(c),'role':'v40_'+role,'chain':ci,'segment':key,'union_position':p,'selection':'Fixed identity/Monday unique exact first half then exact second half'} for p,(d,c) in enumerate(zip(seg['date_ids'],dates[s:s+n])))
   out.append(r)
(O/'short_results.json').write_text(json.dumps(out,indent=2));np.savez_compressed(O/'short_segments.npz',**arrays)
with (O/'short_date_map.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['TS','calendar_date','role','chain','segment','union_position','selection']);w.writeheader();w.writerows(rows)
print(json.dumps([dict(key=r['key'],n=r['n'],starts=r['first_half_starts'],accepted=r['accepted'],date=r['candidate_dates'][0] if r['first_half_starts']==1 else None,check=r.get('check')) for r in out],indent=2))
