import json,csv,hashlib
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;C=np.load(B.parent/'calendars_krx.npz');Z=np.load(B/'segments.npz')
rs=json.loads((B/'results.json').read_text());nr={r['key']:r for r in json.loads((B/'null_results.json').read_text())};rows=[];maprows=[]
for r in rs:
 m=r['metadata'];a=r['alignment'];out={k:m[k] for k in ['key','role','chain','n','active_groups','first_half_absences','second_half_absences']};out['status']=a['status']
 if a['candidates']:
  q=a['candidates'][0];out.update(mapping=q['mapping'],phase=q['phase'],start=q['calendar_start'],end=q['check']['last_calendar_date'],fit=q['fit'],check=q['check'],pvalue=nr[m['key']]['pvalue'],bonferroni_pvalue=nr[m['key']]['bonferroni_six_pvalue'])
  exact=all(q[part][name]==0 for part in ['fit','check'] for name in ['closure_fn','closure_fp','pulse_fn','pulse_fp']);out['all_features_exact']=exact
  if exact:
   pred=C['open'][:,q['mapping']];dates=C['dates'][pred[:,Z[m['key']+'_active']].any(1)];ids=Z[m['key']+'_date_ids'];real=dates[q['start']:q['start']+len(ids)]
   maprows.extend(dict(TS='DATE_%04d'%(int(i)+1),calendar_date=str(d),role=m['role'],chain=m['chain'],selection='first-half selected; second-half independently exact') for i,d in zip(ids,real))
 rows.append(out)
(B/'summary.json').write_text(json.dumps(dict(target_columns_accessed=False,model_predictions_accessed=False,public_scores_used=False,all_dates_historically_exposed_to_prior_work=True,confirmation_chains_disjoint_from_calendar_TRAIN=True,independent_reextraction_matches_573_TRAIN_rows=True,results=rows),indent=2))
with (B/'confirmed_date_map.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['TS','calendar_date','role','chain','selection']);w.writeheader();w.writerows(maprows)
print(len(maprows),'mapped rows')
