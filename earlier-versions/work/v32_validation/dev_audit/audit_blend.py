"""Independent DEV-only audit of the already chosen 50/50 reader blend."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path('work/v32_validation');OUT=ROOT/'dev_audit'
bank=json.load(open(ROOT/'dev/all_pairs.json'));parts=json.load(open(ROOT/'partitions.json'))['partitions'];z=np.load(ROOT/'x_metadata.npz');rid=z['rid'];M=z['M'];G=z['G'];names=['legacy','active','bayes','active_bayes','legacy_bayes']
pred={n:np.load(f'work/v32/dev_{n}_predictions.npz')['all_pairs'] for n in names};assert all(a.shape==(len(bank),len(G)) for a in pred.values());assert np.allclose(pred['legacy_bayes'],.5*pred['legacy']+.5*pred['bayes'],atol=1e-12)
needed={int(rid[r['source'],a]) for r in bank for a in np.flatnonzero(M[r['source']])};target={int(r['ROW_ID']):float(r['target']) for r in csv.DictReader(open('data/y_train_Ppwhaz8.csv')) if int(r['ROW_ID']) in needed}
assert all(r['chain'] in parts['dev'] for r in bank);assert not(set(r['chain'] for r in bank)&set(parts['final']))
rows=[]
for k,r in enumerate(bank):
 i,j,ci=r['source'],r['successor'],r['chain']
 for g in range(1,5):
  mm=(G==g)&M[i];ix=np.flatnonzero(mm);ids=rid[i,ix];y=np.array([target[int(id)] for id in ids]);valid=np.isfinite(y);ix=ix[valid];y=y[valid]>0
  if not len(y):continue
  p={n:pred[n][k,ix]>0 for n in names};b=p['legacy'];c=p['legacy_bayes'];flip=b!=c
  rows.append(dict(chain=ci,source=i,successor=j,group=g,lag=r['active_lags'][g-1],stratum=r['strata'][g-1],dense=bool(M[i].sum()>=250),common=bool(M[j,G==g].sum()>=20),n=len(y),hits={n:int((v==y).sum()) for n,v in p.items()},changed=int(flip.sum()),wins=int(((c==y)&flip).sum()),losses=int(((b==y)&flip).sum())))

def summary(rs):
 n=sum(r['n'] for r in rs);hits={name:sum(r['hits'][name] for r in rs) for name in names};wins=sum(r['wins'] for r in rs);losses=sum(r['losses'] for r in rs);changed=wins+losses
 return dict(n=n,accuracy={name:h/n if n else None for name,h in hits.items()},net_correct=wins-losses,gain=(wins-losses)/n if n else None,changed=changed,wins=wins,losses=losses,flip_success=wins/changed if changed else None)

def bootstrap(rs):
 cis=sorted({r['chain'] for r in rs});v=np.array([[sum(r['n'] for r in rs if r['chain']==ci),sum(r['wins'] for r in rs if r['chain']==ci),sum(r['losses'] for r in rs if r['chain']==ci)] for ci in cis]);rng=np.random.default_rng(300932);boot=v[rng.integers(len(v),size=(20000,len(v)))].sum(1);gain=(boot[:,1]-boot[:,2])/boot[:,0];flip=np.divide(boot[:,1],boot[:,1]+boot[:,2],out=np.full(len(boot),np.nan),where=(boot[:,1]+boot[:,2])>0)
 return dict(chains=cis,effective_chain_count=len(cis),gain_95pct=np.quantile(gain,[.025,.975]).tolist(),flip_success_95pct=np.nanquantile(flip,[.025,.975]).tolist(),bootstrap_fraction_gain_positive=float(np.mean(gain>0)),leave_one_chain_out={ci:summary([r for r in rs if r['chain']!=ci]) for ci in cis})

result=dict(scope='DEV ONLY; no final target values retained or evaluated',blend_margin_reproduced_exactly=True,all=summary(rows),by_dense={str(v):summary([r for r in rows if r['dense']==v]) for v in [False,True]},by_group={g:summary([r for r in rows if r['group']==g]) for g in range(1,5)},by_stratum={s:summary([r for r in rows if r['stratum']==s]) for s in [1,2,3]},by_lag={k:summary([r for r in rows if r['lag']==k]) for k in sorted(set(r['lag'] for r in rows))},by_chain={c:summary([r for r in rows if r['chain']==c]) for c in sorted(set(r['chain'] for r in rows))},bootstrap=bootstrap(rows),dense_bootstrap=bootstrap([r for r in rows if r['dense']]))
result['known_common_successor_only']=summary([r for r in rows if r['common']]);a=np.load('work/v32/dev_reader_comparison.npy');assert a[:,4].sum()==result['known_common_successor_only']['n'];assert np.allclose(a[:,5:].sum(0)/a[:,4].sum(),list(result['known_common_successor_only']['accuracy'].values()))
(OUT/'blend_audit.json').write_text(json.dumps(result,indent=2));(OUT/'blend_audit_rows.json').write_text(json.dumps(rows,indent=2));print(json.dumps(result,indent=2))
