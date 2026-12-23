"""X-only disjoint-period eligibility and prespecified null date check."""
import json,csv,sys,hashlib
from pathlib import Path
import numpy as np
B=Path('work/v38_calendar');O=Path(__file__).resolve().parent
sys.path.insert(0,str(B));from alignment import weekday,permute_week_blocks
policy={'purpose':'Map uncertainty and disjoint chronology checks only; no target or prediction reads','null':'999 joint 5-session block permutations within each half; repeat full unique-exact first-half search, then exact second-half. Family correction includes all 3 searched short segments.','seed':400173,'purge':'Exclude source date if any of the four market 20 historical plus next target native sessions intersect the union of admitted TRAIN native 20+next sessions. More conservative than per-row groups.','strict_sensitivity':'Further exclude source dates intersecting any old DEV/FINAL/c9 feature/target market session, union across all groups.','candidate_model_selection':'None: calendar criteria only; all accepted segments retained','historical_label_status':'Past research exposure unknown for individual labels, known globally. New calendar periods are additional, not certified untouched labels.'}
(O/'staging_policy.json').write_text(json.dumps(policy,indent=2))
C=np.load(B/'calendars_corrected_2025.npz');native=[C['dates'][C['open'][:,g]] for g in range(4)]
def windows(d):
 w=set()
 for dates in native:
  j=np.searchsorted(dates,np.datetime64(d),side='right')-1
  if j<19 or j+1>=len(dates):continue
  w.update(str(q) for q in dates[j-19:j+2])
 return w
old=list(csv.DictReader(open('work/v39_external/date_coverage/extended_date_map.csv')))
train=set().union(*(windows(r['calendar_date']) for r in old if r['role']=='TRAIN'))
validation=set().union(*(windows(r['calendar_date']) for r in old if r['role']!='TRAIN'))
rows=list(csv.DictReader(open(O/'short_date_map.csv')))
for r in rows:
 w=windows(r['calendar_date']);r['train_window_overlap_count']=len(w&train);r['old_validation_window_overlap_count']=len(w&validation);r['eligible_train_purged']=int(not(w&train));r['eligible_strict_disjoint']=int(not(w&(train|validation)))
with open(O/'staged_date_map.csv','w',newline='') as f:
 wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
summary={}
for seg in sorted({r['segment'] for r in rows}):
 rr=[r for r in rows if r['segment']==seg]
 summary[seg]={'n_dates':len(rr)}
 for name in ['eligible_train_purged','eligible_strict_disjoint']:
  q=[r for r in rr if r[name]];summary[seg][name]={'n':len(q),'first':q[0]['calendar_date'] if q else None,'last':q[-1]['calendar_date'] if q else None,'TS':[r['TS'] for r in q]}
(O/'staging_summary.json').write_text(json.dumps(summary,indent=2))
Z=np.load(O/'short_segments.npz');results=json.load(open(O/'short_results.json'));rng=np.random.default_rng(policy['seed']);nr=[]
for r in results:
 if not r['accepted']:continue
 key=r['key'];a=Z[key+'_active'];segment={k:Z[key+'_'+k] for k in ['active','presence','pulse','date_ids']};m=segment['presence'];e=segment['pulse'];n=len(e);cut=n//2
 take=C['open'][:,a].any(1);dates=C['dates'][take];p=C['open'][take];wd=weekday(dates)
 fit_unique=check_exact=0
 for _ in range(999):
  seg=permute_week_blocks(segment,rng);mm=seg['presence'];ee=seg['pulse'];starts=np.arange(len(dates)-n+1)
  for k in range(cut):
   starts=starts[(p[starts+k][:,a]==mm[k,a]).all(1)&((wd[starts+k]==0)==ee[k])]
   if not len(starts):break
  if len(starts)!=1:continue
  fit_unique+=1;s=int(starts[0]);check_exact+=int((p[s+cut:s+n][:,a]==mm[cut:,a]).all() and ((wd[s+cut:s+n]==0)==ee[cut:]).all())
 nr.append({'segment':key,'n':n,'null_first_half_unique':fit_unique,'null_exact_second_half':check_exact,'p':(check_exact+1)/1000,'family_bonferroni':min(1,(check_exact+1)/1000*len(results))})
(O/'null_results.json').write_text(json.dumps(nr,indent=2));print(json.dumps(summary,indent=2));print(json.dumps(nr,indent=2))
