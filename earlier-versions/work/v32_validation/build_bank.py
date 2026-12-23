"""Build X-only, fixed 21-union-day validation banks with locked chain roles.

No target file is opened here. Panel integer indices equal DATE suffix minus 1.
"""
import csv,hashlib,json,pickle
from pathlib import Path
import numpy as np

OUT=Path('work/v32_validation')
XPATH=Path('data/X_train_9xQjqvZ.csv')
PART=OUT/'partitions.json'

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def metadata():
 cache=OUT/'x_metadata.npz'
 if cache.exists():return np.load(cache)
 rows=[];allocation_group={}
 with XPATH.open() as f:
  for r in csv.DictReader(f):
   day=int(r['TS'][5:])-1;allocation=r['ALLOCATION'];group=int(r['GROUP']);allocation_group[allocation]=group
   rows.append((day,allocation,int(r['ROW_ID']),bool(r['RET_1']) and np.isfinite(float(r['RET_1']))))
 allocations=sorted(allocation_group);ix={a:k for k,a in enumerate(allocations)};M=np.zeros((2522,len(ix)),bool);rid=np.full(M.shape,-1,np.int64)
 for day,a,r,finite in rows:M[day,ix[a]]=finite;rid[day,ix[a]]=r
 G=np.array([allocation_group[a] for a in allocations]);np.savez(cache,M=M,rid=rid,G=G,allocations=allocations)
 return np.load(cache)

def pair_info(i,j,path,M,G):
 active=np.array([(M[path][:,G==g].sum(1)>=20).sum() for g in range(1,5)],int)
 source=np.array([M[i,G==g].sum()>=20 for g in range(1,5)])
 dest=np.array([M[j,G==g].sum()>=20 for g in range(1,5)])
 # 0 source unavailable, 1 readable, 2 true target predates destination window,
 # 3 group absent from successor. No labels are used to choose a stratum.
 stratum=np.where(~source,0,np.where(~dest,3,np.where((active>=1)&(active<=20),1,2)))
 return dict(active_lags=active.tolist(),source_present=source.tolist(),destination_present=dest.tolist(),strata=stratum.tolist())

def make_scenario(role,trial,ids,chains,M,G):
 rng=np.random.default_rng((321000 if role=='dev' else 322000)+trial);selected=[];queries=[];records=[];segments=[]
 for ci in ids:
  c=chains[ci];dense=np.flatnonzero(M[c].sum(1)>=250)
  if not len(dense):continue
  start=int(dense[0]);stop=min(len(c),int(dense[-1])+22)
  # Offset is chosen once from X-only geometry. There is no score-dependent search.
  offset=int(rng.integers(0,21));ks=list(range(start+offset,stop,21))
  if len(ks)<2:continue
  selected.extend(c[k] for k in ks);segments.append(dict(chain=ci,start=start,stop=stop,phase=offset))
  for k,kj in zip(ks,ks[1:]):
   i,j=c[k],c[kj]
   if M[i].sum()<250:continue
   queries.append(i);records.append(dict(source=i,successor=j,chain=ci,union_gap=21,**pair_info(i,j,c[k+1:kj+1],M,G)))
 return dict(role=role,trial=trial,selected=sorted(set(selected)),queries=sorted(queries),pairs=records,segments=segments,notes='Terminal context dates are not scored; unreadability arises from active lag21 or missing destination group, not from synthetic terminal targets.')

def main():
 part=json.load(open(PART));raw=Path('work/v25/refined.pkl');assert sha(raw)==part['refined_sha256'];chains=[[int(d)-1 for d in c] for c in pickle.load(open(raw,'rb'))['chains']];z=metadata();M=z['M'];G=z['G'];rid=z['rid'];summaries={};bankfiles={}
 train=[]
 for ci in part['partitions']['train']:
  c=chains[ci]
  for k in range(len(c)-21):
   i,j=c[k],c[k+21];train.append(dict(source=i,successor=j,chain=ci,union_gap=21,**pair_info(i,j,c[k+1:k+22],M,G)))
 p=OUT/'train_pairs.json';p.write_text(json.dumps(train,indent=2));bankfiles[p.name]=sha(p)
 for role in ['dev','final']:
  folder=OUT/role;folder.mkdir(exist_ok=True);summaries[role]=[]
  all_pairs=[]
  for ci in part['partitions'][role]:
   c=chains[ci]
   for k in range(len(c)-21):
    i,j=c[k],c[k+21];all_pairs.append(dict(source=i,successor=j,chain=ci,union_gap=21,dense_source=bool(M[i].sum()>=250),**pair_info(i,j,c[k+1:k+22],M,G)))
  p=folder/'all_pairs.json';p.write_text(json.dumps(all_pairs,indent=2));bankfiles[str(p.relative_to(OUT))]=sha(p)
  for trial in range(8):
   c=make_scenario(role,trial,part['partitions'][role],chains,M,G);name=f'union21_{trial:02d}';path=folder/(name+'.json');path.write_text(json.dumps(c,indent=2));bankfiles[str(path.relative_to(OUT))]=sha(path)
   nrow=int(sum(M[i].sum() for i in c['queries']));counts={k:0 for k in ['readable','target_outside_window','destination_group_absent']}
   for r in c['pairs']:
    for g,s in enumerate(r['strata'],1):
     if s:counts[{1:'readable',2:'target_outside_window',3:'destination_group_absent'}[s]]+=int(M[r['source'],G==g].sum())
   # These are X-only geometry statistics, not model scores or target correlations.
   summaries[role].append(dict(name=name,candidates=len(c['selected']),queries=len(c['queries']),rows=nrow,chains=len(c['segments']),candidate_mean_allocations=float(M[c['selected']].sum(1).mean()) if c['selected'] else None,stratum_rows=counts))
 manifest=dict(protocol='v32_union21_locked_v1',partitions_sha256=sha(PART),x_metadata_sha256=sha(OUT/'x_metadata.npz'),union_step=21,active_day_rule='At least20 allocations of a group present on the source-exclusive/destination-inclusive reconstructed chain path.',dense_source_min_allocations=250,scenario_count_per_role=8,random_seed_dev=321000,random_seed_final=322000,model_selection_role='dev',final_role='locked until policy and both prediction files are frozen',files=bankfiles,x_only_geometry=summaries,limitations=['Union21 is a structural hypothesis to test, not a fact inferred from public scores.','Reconstructed chains can contain errors and split-day fragments; final strata must not be filtered post hoc using targets.','Pool sizes reflect available held-out dense chains and are smaller than120; do not report accuracy as a calibrated leaderboard forecast.','Offsets reuse dates and only four dev/five final dense long chains exist; effective sample size is at chain level.','Final chains had historical exposure before v32; the lock applies only to current v32 model selection.'])
 (OUT/'bank_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(summaries,indent=2))

if __name__=='__main__':main()
