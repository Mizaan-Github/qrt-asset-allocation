"""Separate supplementary chain9 fixed-model replication; no model selection."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,csv,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parent;B=O.parent;W=B.parent.parent
sys.path.insert(0,str(O));from validate import labels,metrics,bootstrap
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
MAP=W/'work/v39_external/date_coverage/additional_date_map.csv'
POLICY=dict(selection='All rows on exact X-only confirmed supplementary FINAL chain9; all other calendars rejected. Fixed six TRAIN coefficients, no fitting or thresholds.',
 primary='All complete feature rows: fixed calibrated factor vs source RET1; separate supplementary corroboration, not the original v38 replacement gate.',
 diagnostic='Known-successor rows with both endpoints confirmed and native-session calendar lag>20, preserving no-common allocation exclusion.',
 bootstrap='20 union-session blocks, 10000 paired draws, seed39039, one chain; no between-chain uncertainty.',
 authorization='Root requested supplementary FINAL c9 replication, freeze predictions before Y; no model/map change.',
 forbidden='No selecting groups/dates/thresholds based on labels or changing original DEV/FINAL gate.')

def prepare():
 (O/'supplementary_c9_policy.json').write_text(json.dumps(POLICY,indent=2)+'\n')
 mp=pd.read_csv(MAP);assert set(mp.chain)=={9} and set(mp.role)=={'final'} and mp.TS.is_unique
 original=pd.read_csv(W/'work/v38_calendar/factor_date_map.csv');assert not set(mp.TS)&set(original.TS)
 cal=np.load(W/'work/v38_calendar/calendars_corrected_2025.npz');union=cal['dates'][cal['open'].any(1)]
 u=np.searchsorted(union,mp.calendar_date.to_numpy(dtype='datetime64[D]'));mp['temporal_block']=(u-u.min())//20
 cols=['RET_%d'%k for k in range(1,21)];x=[]
 for ch in pd.read_csv('data/X_train_9xQjqvZ.csv',usecols=['ROW_ID','TS','GROUP']+cols,chunksize=40000):x.append(ch[ch.TS.isin(mp.TS)])
 x=pd.concat(x,ignore_index=True).merge(mp,on='TS',validate='many_to_one')
 model=json.loads((B/'target_frozen_model.json').read_text());coef=np.array(model['coefficients'])
 fac=pd.read_csv(B/'market_returns.csv');fac.index=fac.date.to_numpy(dtype='datetime64[D]')
 records=[];coverage=[]
 for g in range(1,5):
  q=x[x.GROUP==g].copy();native=cal['dates'][cal['open'][:,g-1]];f=fac['g%d'%g].reindex(pd.Index(native)).to_numpy(float)
  pos=np.searchsorted(native,q.calendar_date.to_numpy(dtype='datetime64[D]'));assert np.all(native[pos]==q.calendar_date.to_numpy(dtype='datetime64[D]'))
  ids=pos[:,None]-np.arange(20)[None,:];r=q[cols].to_numpy(float);f20=f[np.clip(ids,0,len(native)-1)];fn=f[np.minimum(pos+1,len(native)-1)]
  den=np.sum(f20**2,axis=1);sd=np.std(r,axis=1,ddof=0)
  keep=(ids>=0).all(1)&(pos+1<len(native))&np.isfinite(r).all(1)&np.isfinite(f20).all(1)&np.isfinite(fn)&(den>0)&(sd>0)
  pred=np.sum(f20[keep]*r[keep],axis=1)/den[keep]*fn[keep]
  t=q.loc[keep,['ROW_ID','TS','GROUP','chain','calendar_date','temporal_block']].copy()
  z=np.zeros((len(t),6));z[:,0]=np.clip(r[keep,0]/sd[keep],-5,5);z[:,1]=np.clip(pred/sd[keep],-5,5);z[:,g+1]=1
  t['baseline']=(r[keep,0]>0).astype(int);t['candidate']=(z@coef>0).astype(int);t['linear_score']=z@coef
  t['target_calendar_date']=native[pos[keep]+1].astype(str);t['pure_factor']=(pred>0).astype(int)
  records.append(t);coverage.append(dict(group=g,source_rows=len(q),eligible_rows=int(keep.sum())))
 rows=pd.concat(records,ignore_index=True);assert rows.ROW_ID.is_unique
 bank=json.loads((W/'work/v32_validation/final/all_pairs.json').read_text());dm={int(r.TS[5:])-1:np.datetime64(r.calendar_date) for r in mp.itertuples(index=False)}
 meta=np.load(W/'work/v32_validation/x_metadata.npz');rid_to_ai={int(v):int(ai) for i in dm for ai,v in enumerate(meta['rid'][i]) if v>=0}
 by_source={r['source']:r for r in bank if r['chain']==9};cumulative=cal['open'].cumsum(0);outside=[]
 for r in rows.itertuples(index=False):
  i=int(r.TS[5:])-1;b=by_source.get(i);yes=False
  if b and b['successor'] in dm and meta['M'][b['successor'],rid_to_ai[r.ROW_ID]]:
   a=np.searchsorted(cal['dates'],dm[i]);j=np.searchsorted(cal['dates'],dm[b['successor']]);lag=int(cumulative[j,r.GROUP-1]-cumulative[a,r.GROUP-1]);yes=lag>20
  outside.append(yes)
 rows['known_outside']=outside
 rows.to_csv(O/'supplementary_c9_frozen_rows.csv.gz',index=False)
 pths=[Path(__file__),O/'supplementary_c9_policy.json',MAP,B/'target_frozen_model.json',B/'market_returns.csv',W/'work/v38_calendar/calendars_corrected_2025.npz',O/'supplementary_c9_frozen_rows.csv.gz']
 fr=dict(targets_accessed=False,rows=len(rows),dates=int(rows.TS.nunique()),known_outside_rows=int(rows.known_outside.sum()),coverage=coverage,
  hashes={str(p.relative_to(W)):sha(p) for p in pths})
 (O/'supplementary_c9_freeze.json').write_text(json.dumps(fr,indent=2)+'\n');print(json.dumps({k:v for k,v in fr.items() if k!='hashes'},indent=2))

def evaluate():
 auth=json.loads((O/'authorization.json').read_text());assert 'supplementary_c9' in auth['allowed_roles']
 fr=json.loads((O/'supplementary_c9_freeze.json').read_text())
 for p,h in fr['hashes'].items():assert sha(W/p)==h,p
 q=pd.read_csv(O/'supplementary_c9_frozen_rows.csv.gz');q['truth']=labels(q.ROW_ID)
 res=dict(primary=metrics(q),known_outside=metrics(q[q.known_outside]),bootstrap=bootstrap(q),known_outside_bootstrap=bootstrap(q[q.known_outside]),
  by_group={str(g):metrics(t) for g,t in q.groupby('GROUP')},by_block={str(g):metrics(t) for g,t in q.groupby('temporal_block')},
  limitation='Supplementary chain9 only, correlated source windows and previously exposed historical labels; fixed model, no retuning.')
 (O/'supplementary_c9_metrics.json').write_text(json.dumps(res,indent=2)+'\n');q.to_csv(O/'supplementary_c9_evaluated_rows.csv.gz',index=False);print(json.dumps(res,indent=2))
if __name__=='__main__':{'prepare':prepare,'evaluate':evaluate}[sys.argv[1]]()
