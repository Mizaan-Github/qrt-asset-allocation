"""Strict paired evaluator; final targets are loaded only after prediction freeze.

Prediction input: NPZ, each array is (len(pairs),278), allocation order from
x_metadata.npz['allocations']. For --kind pairs, key='all_pairs'; for scenarios,
keys='union21_00' ... 'union21_07', rows in each JSON's pairs order.

Example development:
 python evaluate.py --role dev --kind pairs --candidate cand.npz --reference ref.npz
Final requires first --freeze policy.json, then a second call without --freeze.
The policy JSON must contain policy and training_chain_ids, a subset of TRAIN.
"""
import argparse,csv,datetime,hashlib,json
from pathlib import Path
import numpy as np

OUT=Path('work/v32_validation');Y=Path('data/y_train_Ppwhaz8.csv')
STRATA={1:'readable',2:'target_outside_window',3:'destination_group_absent'}

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def inputs(args):
 manifest=json.load(open(OUT/'bank_manifest.json'));parts=json.load(open(OUT/'partitions.json'))
 assert sha(OUT/'partitions.json')==manifest['partitions_sha256']
 assert sha(OUT/'x_metadata.npz')==manifest['x_metadata_sha256']
 names=['all_pairs'] if args.kind=='pairs' else [f'union21_{i:02d}' for i in range(8)]
 banks={}
 for name in names:
  p=OUT/args.role/(name+'.json');assert sha(p)==manifest['files'][str(p.relative_to(OUT))]
  data=json.load(open(p));pairs=data if isinstance(data,list) else data['pairs'];assert all(r['chain'] in parts['partitions'][args.role] for r in pairs);banks[name]=pairs
 candidate=np.load(args.candidate);reference=np.load(args.reference);assert set(candidate.files)==set(reference.files)==set(names)
 z=np.load(OUT/'x_metadata.npz');nalloc=len(z['G'])
 for name,pairs in banks.items():
  assert candidate[name].shape==reference[name].shape==(len(pairs),nalloc)
 signature=dict(bank_sha256=sha(OUT/'bank_manifest.json'),partitions_sha256=sha(OUT/'partitions.json'),kind=args.kind,prediction_type=args.prediction_type,candidate_sha256=sha(args.candidate),reference_sha256=sha(args.reference))
 return banks,candidate,reference,z,parts,signature

def frozen_guard(args,signature,parts):
 p=OUT/'final_freeze.json'
 if args.freeze:
  assert args.role=='final','Freeze applies only to final; development remains open.'
  policy=json.load(open(args.freeze));assert isinstance(policy.get('policy'),str) and policy['policy'].strip();training=policy.get('training_chain_ids');assert training and set(training)<=set(parts['partitions']['train']),'Final evaluation models must be fitted only on frozen TRAIN chains.'
  models={str(f):sha(f) for f in policy.get('model_files',[])}
  record=dict(**signature,policy_sha256=sha(args.freeze),policy=policy,model_sha256=models,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),target_metrics_opened=False)
  if p.exists():
   old=json.load(open(p));assert all(old[k]==record[k] for k in signature) and old['policy_sha256']==record['policy_sha256'],'Final already frozen with a different candidate; do not retune on final.'
  else:p.write_text(json.dumps(record,indent=2))
  print('Frozen inputs and policy. No target file was opened.');return False
 if args.role=='final':
  assert p.exists(),'First freeze exact policy and both prediction files with --freeze policy.json.'
  record=json.load(open(p));assert all(record[k]==v for k,v in signature.items()),'Final inputs differ from frozen files.'
  for f,h in record['model_sha256'].items():assert sha(f)==h,'A frozen model was modified.'
  record['target_metrics_opened']=True;record['first_opened_utc']=record.get('first_opened_utc',datetime.datetime.now(datetime.timezone.utc).isoformat());p.write_text(json.dumps(record,indent=2))
 return True

def convert(v,kind):
 assert np.all(np.isfinite(v)),'Predictions contain NaN/Inf on evaluated rows.'
 if kind=='binary':assert np.isin(v,[0,1]).all();return v.astype(bool)
 if kind=='probability':assert ((v>=0)&(v<=1)).all();return v>.5
 return v>0

def stats(records):
 n=int(sum(r['n'] for r in records));rh=int(sum(r['reference_hits'] for r in records));ch=int(sum(r['candidate_hits'] for r in records));changed=int(sum(r['changed'] for r in records))
 return dict(n=n,reference=rh/n if n else None,candidate=ch/n if n else None,gain=(ch-rh)/n if n else None,net_correct=ch-rh,changed=changed)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--role',choices=['dev','final'],required=True);ap.add_argument('--kind',choices=['pairs','scenarios'],default='pairs');ap.add_argument('--candidate',type=Path,required=True);ap.add_argument('--reference',type=Path,required=True);ap.add_argument('--prediction-type',choices=['binary','probability','margin'],default='binary');ap.add_argument('--freeze',type=Path);args=ap.parse_args()
 banks,candidate,reference,z,parts,signature=inputs(args)
 if not frozen_guard(args,signature,parts):return
 # No target access occurs above this line.
 rid=z['rid'];M=z['M'];G=z['G'];needed={int(rowid) for pairs in banks.values() for r in pairs for rowid in rid[r['source']] if rowid>=0}
 target={int(r['ROW_ID']):float(r['target']) for r in csv.DictReader(Y.open()) if int(r['ROW_ID']) in needed};records=[];seen=set();excluded=0
 for name,pairs in banks.items():
  cp=candidate[name];rp=reference[name]
  for k,r in enumerate(pairs):
   i=r['source'];ys=np.array([target.get(int(rowid),np.nan) for rowid in rid[i]])
   for g in range(1,5):
    m=(G==g)&M[i]&np.isfinite(ys);s=r['strata'][g-1]
    if s==0 or not m.any():continue
    y=ys[m]>0;c=convert(cp[k,m],args.prediction_type);b=convert(rp[k,m],args.prediction_type);seen.update(rid[i,m].tolist());excluded+=int(((G==g)&M[i]&~np.isfinite(ys)).sum())
    records.append(dict(scenario=name,chain=r['chain'],source=i,group=g,active_lag=r['active_lags'][g-1],stratum=STRATA[s],dense_source=bool(M[i].sum()>=250),n=int(m.sum()),reference_hits=int((b==y).sum()),candidate_hits=int((c==y).sum()),changed=int((b!=c).sum())))
 result=dict(role=args.role,kind=args.kind,signature=signature,overall=stats(records),unique_row_ids=len(seen),missing_target_rows_excluded=excluded,by_stratum={s:stats([r for r in records if r['stratum']==s]) for s in STRATA.values()},by_group={g:stats([r for r in records if r['group']==g]) for g in range(1,5)},by_dense_source={str(v):stats([r for r in records if r['dense_source']==v]) for v in [False,True]},by_scenario={name:stats([r for r in records if r['scenario']==name]) for name in banks},by_chain={ci:stats([r for r in records if r['chain']==ci]) for ci in sorted(set(r['chain'] for r in records))},limits='Post-selection descriptive audit; historical chain exposure and small effective chain count remain. Do not tune after final metrics are opened.')
 cs=np.array([[v['n'],v['net_correct']] for v in result['by_chain'].values()],float)
 if len(cs)>=2:
  rng=np.random.default_rng(329001);boot=cs[rng.integers(len(cs),size=(5000,len(cs)))].sum(1);result['chain_bootstrap_gain_95pct']=np.quantile(boot[:,1]/boot[:,0],[.025,.975]).tolist()
 result['effective_scored_chains']=len(cs);stem=f'{args.role}_{args.kind}_{signature["candidate_sha256"][:12]}';(OUT/(stem+'_metrics.json')).write_text(json.dumps(result,indent=2));(OUT/(stem+'_rows.json')).write_text(json.dumps(records,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
