"""Repeat unique exact first-half search under joint five-session null blocks."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
B=Path('work/v38_calendar');OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(B))
from alignment import weekday,permute_week_blocks
policy=dict(n_permutations=999,seed=39019,selected_segment='final_c9_s0',family_size=3,
 statistic='One if a unique exact first-half start also matches the second half exactly; zero otherwise',
 null='Joint presence/pulse blocks of five sessions, independently permuted inside each half; fixed identity mapping and Monday phase; every admissible calendar start re-searched',
 target_read=False,prediction_read=False,
 extension_policy_sha256=hashlib.sha256((OUT/'policy.json').read_bytes()).hexdigest())
(OUT/'null_policy.json').write_text(json.dumps(policy,indent=2))
C=np.load(B/'calendars_corrected_2025.npz');Z=np.load(B/'confirmation/segments.npz');key=policy['selected_segment']
seg={k:Z[key+'_'+k] for k in ['presence','pulse','active','date_ids']};active=seg['active'];n=len(seg['pulse']);cut=n//2
take=C['open'][:,active].any(1);dates=C['dates'][take];p=C['open'][take][:,active];pulse=weekday(dates)==0
def check(s):
 m=s['presence'][:,active];e=s['pulse'];starts=np.arange(len(dates)-n+1)
 for k in range(cut):
  starts=starts[(p[starts+k]==m[k]).all(1)&(pulse[starts+k]==e[k])]
  if not len(starts):return 0,0
 if len(starts)!=1:return 0,int(len(starts))
 st=starts[0]
 exact=(p[st+cut:st+n]==m[cut:]).all() and (pulse[st+cut:st+n]==e[cut:]).all()
 return int(exact),1
observed,_=check(seg);rng=np.random.default_rng(policy['seed']);values=[];uniques=0
for i in range(policy['n_permutations']):
 value,nstart=check(permute_week_blocks(seg,rng));values.append(value);uniques+=int(nstart==1)
pvalue=(1+sum(v>=observed for v in values))/(len(values)+1)
result=dict(policy=policy,observed=observed,null_exact_whole_segments=int(sum(values)),null_unique_first_half=uniques,pvalue=pvalue,bonferroni_p=min(1,3*pvalue))
(OUT/'null_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
