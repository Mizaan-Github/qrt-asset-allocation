"""Frozen six-coefficient model, applied only to v38 outside-window fallback.
No labels or leaderboard feedback are read. Saves research candidate only.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
B=Path(__file__).resolve().parent;W=B.parent.parent;O=B/'test_candidate';O.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
model=json.load(open(B/'target_frozen_model.json'))
assert model['frozen_before_dev_final_labels'] is True
assert model['factor_returns_sha256']==sha(B/'market_returns.csv')
calpath=W/'work/v38_calendar/calendars_corrected_2025.npz';assert model['calendar_sha256']==sha(calpath)
basepath=W/'outputs/experimental/submission_qrt_v38_experimental.csv'
assert sha(basepath)=='d1ec0a966133f37189203a2c9fb0b6678d84ea8503d61e1d4e002cf639f9da17'
policy=dict(source_model_sha256=sha(B/'target_frozen_model.json'),baseline_sha256=sha(basepath),
 mask='Only v38 outside_source_RET1 blocks, common allocations, complete factor inputs',
 preserve='All observed window reads, original momentum fallback modes, terminal date, unavailable prices or allocation returns',
 threshold=.5,hyperparameter_changes=False,public_score_row_selection=False,status='Research candidate, requires disjoint validation and independent audit before release')
(O/'policy.json').write_text(json.dumps(policy,indent=2))
rc=[f'RET_{k}' for k in range(1,21)]
x=pd.read_csv('data/X_test_1zTtEnD.csv',usecols=['ROW_ID','TS','ALLOCATION','GROUP']+rc)
mp=pd.read_csv(W/'work/v38_calendar/final_calendar/test_date_map.csv')[['TS','calendar_date']]
x=x.merge(mp,on='TS',validate='many_to_one')
assert len(x)==31870 and x.ROW_ID.is_unique and x.calendar_date.notna().all()
base=pd.read_csv(basepath);pred=base.set_index('ROW_ID').prediction.copy()
blocks=json.load(open(W/'work/v38_calendar/candidate/blocks.json'))
available={(ts,a) for ts,a in zip(x.TS,x.ALLOCATION)}
allowed=set()
for r in blocks:
 if r['action']!='outside_source_RET1':continue
 q=x[(x.TS==r['date'])&(x.GROUP==r['group'])]
 for row in q.itertuples():
  if (r['successor'],row.ALLOCATION) in available:
   assert pred.loc[row.ROW_ID]==int(row.RET_1>0)
   allowed.add(int(row.ROW_ID))
# Two source allocations are absent at their successor: preserve their v38 bits.
assert len(allowed)==sum(r['common_rows'] for r in blocks if r['action']=='outside_source_RET1')==12046
x=x[x.ROW_ID.isin(allowed)].copy()
cal=np.load(calpath);fac=pd.read_csv(B/'market_returns.csv');fac.index=fac.date.to_numpy(dtype='datetime64[D]')
pieces=[];coverage=[]
for g in range(1,5):
 q=x[x.GROUP==g].copy();native=cal['dates'][cal['open'][:,g-1]]
 f=fac[f'g{g}'].reindex(pd.Index(native)).to_numpy(dtype=float)
 pos=np.searchsorted(native,q.calendar_date.to_numpy(dtype='datetime64[D]'))
 assert np.all(native[pos]==q.calendar_date.to_numpy(dtype='datetime64[D]'))
 h=pos[:,None]-np.arange(20)[None,:];r=q[rc].to_numpy(dtype=float)
 assert (h>=0).all() and (pos+1<len(native)).all()
 f20=f[h];fn=f[pos+1];den=np.sum(f20*f20,axis=1);sd=np.std(r,axis=1,ddof=0)
 keep=np.isfinite(r).all(1)&np.isfinite(f20).all(1)&np.isfinite(fn)&(den>0)&(sd>0)
 beta=np.sum(r[keep]*f20[keep],axis=1)/den[keep];p=beta*fn[keep]
 features=np.column_stack([np.clip(r[keep,0]/sd[keep],-5,5),np.clip(p/sd[keep],-5,5),*[np.full(keep.sum(),int(g==k)) for k in range(1,5)]])
 logits=features@np.array(model['coefficients']);bits=(logits>0).astype(int)
 t=q.loc[keep,['ROW_ID','TS','ALLOCATION','GROUP','calendar_date']].copy();t['target_calendar_date']=native[pos[keep]+1].astype(str)
 t['old']=pred.loc[t.ROW_ID].to_numpy();t['new']=bits;t['logit']=logits
 for k,name in enumerate(model['feature_names']):t[name]=features[:,k]
 pred.loc[t.ROW_ID]=bits;pieces.append(t)
 coverage.append(dict(group=g,allowed_rows=len(q),covered=int(keep.sum()),unchanged_unavailable=int((~keep).sum()),flips=int((t.old!=t.new).sum())))
details=pd.concat(pieces,ignore_index=True).sort_values('ROW_ID');details.to_csv(O/'predictions.csv.gz',index=False)
result=base.copy();result['prediction']=result.ROW_ID.map(pred).astype(int)
assert result.prediction.isin([0,1]).all()
assert (result.loc[~result.ROW_ID.isin(allowed),'prediction'].to_numpy()==base.loc[~base.ROW_ID.isin(allowed),'prediction'].to_numpy()).all()
result.to_csv(O/'candidate_v39.csv',index=False)
summary=dict(rows=len(result),allowed_rows=len(allowed),covered_rows=len(details),changes=int((result.prediction!=base.prediction).sum()),positive=int(result.prediction.sum()),coverage=coverage,
 candidate_sha256=sha(O/'candidate_v39.csv'),model_sha256=sha(B/'target_frozen_model.json'),status=policy['status'])
(O/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
