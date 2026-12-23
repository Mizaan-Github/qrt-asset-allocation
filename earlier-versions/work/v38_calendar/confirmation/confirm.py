"""Predeclared X-only independent-chain confirmation of calendar hypothesis.
Reads TS, GROUP, and SIGNED_VOLUME_1 only, never target or prediction arrays.
"""
import sys,json,pickle,hashlib,time
from pathlib import Path
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from alignment import stable_segments,search_segment,DEFAULTS
OUT=Path(__file__).resolve().parent
PART=Path('work/v37_protocol/x_only_partitions_and_legacy_audit.json')
POLICY=dict(purpose='Confirm revised TRAIN-inferred market mapping on component-disjoint DEV and FINAL X-only chains',target_data_accessed=False,predictions_accessed=False,public_scores_used=False,selection='Entire safe refined chain, length >=70; stable_segments availability censoring unchanged; >=6 first-half closures. Top first-half candidate only; no second-half reranking.',search='Same all 24 market permutations, all calendar starts, and all 5 soft volume weekday phases; parameters unchanged.',expected_mapping=['XTKS','XHKG','XKRX','XSHG'],expected_phase=0,defaults=DEFAULTS,calendar_sha256=hashlib.sha256((BASE/'calendars_krx.npz').read_bytes()).hexdigest(),alignment_sha256=hashlib.sha256((BASE/'alignment.py').read_bytes()).hexdigest(),partition_sha256=hashlib.sha256(PART.read_bytes()).hexdigest(),raw_columns=['TS','GROUP','SIGNED_VOLUME_1'])
(OUT/'policy.json').write_text(json.dumps(POLICY,indent=2))
X=pd.read_csv('data/X_train_9xQjqvZ.csv',usecols=POLICY['raw_columns'])
d=X.TS.str.removeprefix('DATE_').astype(int).to_numpy()-1
g=X.GROUP.to_numpy().astype(int)-1
count=np.zeros((2522,4),int);vol=np.zeros((2522,4),int)
np.add.at(count,(d,g),1);np.add.at(vol,(d,g),np.isfinite(X.SIGNED_VOLUME_1.to_numpy()))
pres=count>=20;sv=np.divide(vol,count,out=np.zeros_like(vol,dtype=float),where=count>0)
# Majority of present group fractions is robust to individual missing allocations.
pulse=np.nanmedian(np.where(pres,sv,np.nan),axis=1)>=.9
np.savez_compressed(OUT/'x_only_presence_pulse.npz',count=count,sv=sv,presence=pres,pulse=pulse)
parts=json.loads(PART.read_text())['roles'];chains=pickle.load(open('work/v25/refined.pkl','rb'))['chains']
train=set(parts['train']['safe_date_indices']);metadata=[];arrays={}
for role in ['dev','final']:
 safe=set(parts[role]['safe_date_indices'])
 assert not (train&safe)
 for ci,chain in enumerate(chains):
  ids=np.asarray(chain,dtype=int)-1
  if len(ids)<70 or not set(ids).issubset(safe):continue
  for si,segment in enumerate(stable_segments(pres[ids],pulse[ids],date_ids=ids)):
   key=f'{role}_c{ci}_s{si}'
   for name in ['presence','pulse','active','date_ids']:arrays[f'{key}_{name}']=segment[name]
   cut=len(segment['pulse'])//2
   metadata.append(dict(key=key,role=role,chain=ci,n=len(segment['pulse']),active_groups=(np.flatnonzero(segment['active'])+1).tolist(),first_half_absences=int((~segment['presence'][:cut,segment['active']]).sum()),second_half_absences=int((~segment['presence'][cut:,segment['active']]).sum()),date_ids=segment['date_ids'].tolist()))
(OUT/'segments.json').write_text(json.dumps(metadata,indent=2));np.savez_compressed(OUT/'segments.npz',**arrays)
calendar=np.load(BASE/'calendars_krx.npz');results=[]
for meta in metadata:
 key=meta['key'];segment={k:arrays[key+'_'+k] for k in ['presence','pulse','active','date_ids']}
 t=time.time();r=search_segment(segment,calendar['dates'],calendar['open'],top_k=10)
 results.append(dict(metadata=meta,alignment=r));(OUT/'results.json').write_text(json.dumps(results,indent=2))
 print(key,round(time.time()-t,2),json.dumps((r.get('candidates') or [{'status':r['status']}])[0]),flush=True)
