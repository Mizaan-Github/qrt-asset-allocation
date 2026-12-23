"""One fixed historical replication; never modify the old v32 final lock.

Generate and freeze predictions first, then evaluate with --evaluate.
This is not a new pristine holdout: all dates have historical exposure.
"""
import os, sys, json, pickle, hashlib
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
O=Path('work/v36_reader/replication'); O.mkdir(exist_ok=True)
basepath=Path('work/v32/frozen_final_reference.npz')
policypath=Path('work/v36_reader/policy.json')
sourcepath=Path(__file__)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
z=np.load('/private/tmp/qrt_research/panels.npz')
A=z['A']; G=np.nanmedian(A[:,:,41],axis=0).astype(int); M=np.isfinite(A[:,:,0])
chains=[[int(d)-1 for d in c] for c in pickle.load(open('work/v25/refined.pkl','rb'))['chains']]
parts=json.load(open('work/v32_validation/partitions.json'))['partitions']
train=[d for ci in parts['train'] for d in chains[ci]]
sd=np.nanstd(A[train,:,0],axis=0); assert np.isfinite(sd).all() and (sd>0).all()
R=A[:,:,:20]/sd[None,:,None]
bank=json.load(open('work/v32_validation/final/all_pairs.json'))
v=np.load('work/v33_fallback_validation/validation_masks.npz')
comp=np.full(2522,-1,int); comp[v['source_index']]=v['component_id']
train_comps=set(comp[train].tolist())
base=np.load(basepath)['all_pairs']; assert base.shape==(len(bank),278)
if '--evaluate' not in sys.argv:
    assert not (O/'freeze.json').exists(), 'Freeze already exists; do not regenerate.'
    pred=base.copy(); blocks=[]
    for k,row in enumerate(bank):
        i,j=row['source'],row['successor']
        for g in range(1,5):
            m=(G==g)&M[i]&M[j]
            if m.sum()<20: continue
            errors=np.max(np.abs(R[j,m,14:20]-base[k,m,None]),axis=0)
            hits=np.flatnonzero(errors<1e-8)
            assert len(hits)==1, (i,j,g,errors.tolist())
            lag=int(hits[0]+15)
            if lag==20: continue
            U=R[i,m,:20-lag].astype(float); V=R[j,m,lag:].astype(float)
            r=R[j,m,lag-1].astype(float)
            finite=bool(np.isfinite(U).all() and np.isfinite(V).all() and np.isfinite(r).all())
            if finite:
                pred[k,m]=r+(U-V)@np.linalg.solve(V.T@V+len(r)*np.eye(20-lag),V.T@r)
            blocks.append(dict(source=i,successor=j,group=g,lag=lag,finite=finite,
                               changed=int(((base[k,m]>0)!=(pred[k,m]>0)).sum())))
    assert np.isfinite(pred).all()
    np.savez_compressed(O/'predictions.npz',all_pairs=pred)
    (O/'blocks.json').write_text(json.dumps(blocks,indent=2)+'\n')
    excluded=[r for r in bank if int(comp[r['source']]) in train_comps]
    freeze=dict(status='Predictions fixed before historical replication metrics',
                replication_not_pristine=True,policy=json.load(open(policypath)),
                hashes={str(p):sha(p) for p in [basepath,policypath,sourcepath,O/'predictions.npz']},
                primary='All source rows in FINAL-role components disjoint from TRAIN components; X-only exclusion',
                excluded_components=sorted(set(int(comp[r['source']]) for r in excluded)),
                excluded_pairs=len(excluded),excluded_rows=int(sum(M[r['source']].sum() for r in excluded)),
                criteria=['net gain strictly positive','dense-source gain nonnegative',
                          'strict majority of primary components positive','component-bootstrap95 lower strictly positive'],
                if_failed='Do not select groups, lags or thresholds post hoc. Not validated for promotion.')
    (O/'freeze.json').write_text(json.dumps(freeze,indent=2)+'\n')
    print(json.dumps(dict(frozen=True,corrected_blocks=len(blocks),changed=sum(b['changed'] for b in blocks),
                         excluded_pairs=len(excluded),excluded_components=freeze['excluded_components'])),flush=True)
    sys.exit(0)

freeze=json.load(open(O/'freeze.json'))
for p,s in freeze['hashes'].items(): assert sha(p)==s, p
assert not (O/'metrics.json').exists(), 'One evaluation only; inspect saved result.'
pred=np.load(O/'predictions.npz')['all_pairs']; records=[]
for k,row in enumerate(bank):
    i=row['source']; c=int(comp[i]); primary=c not in train_comps
    for g in range(1,5):
        m=M[i]&(G==g)&np.isfinite(A[i,:,42])
        if not m.any(): continue
        y=A[i,m,42]>0; b=base[k,m]>0; p=pred[k,m]>0
        records.append(dict(source=i,chain=row['chain'],component=c,primary=primary,group=g,
                            dense=bool(M[i].sum()>=250),n=int(m.sum()),base=int((b==y).sum()),
                            candidate=int((p==y).sum()),changed=int((b!=p).sum())))
def summarize(rr):
    n=sum(r['n'] for r in rr); b=sum(r['base'] for r in rr); p=sum(r['candidate'] for r in rr)
    return dict(n=n,base_accuracy=b/n if n else None,candidate_accuracy=p/n if n else None,
                net=p-b,changed=sum(r['changed'] for r in rr))
primary=[r for r in records if r['primary']]
cs=sorted(set(r['component'] for r in primary))
bc={str(c):summarize([r for r in primary if r['component']==c]) for c in cs}
arr=np.array([[v['n'],v['net']] for v in bc.values()]); rng=np.random.default_rng(360361)
bs=arr[rng.integers(len(arr),size=(10000,len(arr)))].sum(1)
ci=np.quantile(bs[:,1]/bs[:,0],[.025,.975]).tolist()
out=dict(all=summarize(records),primary=summarize(primary),dense=summarize([r for r in primary if r['dense']]),
         by_component=bc,by_group={str(g):summarize([r for r in primary if r['group']==g]) for g in range(1,5)},
         primary_component_bootstrap95=ci,replication_not_pristine=True)
out['criteria']=dict(positive=out['primary']['net']>0,dense_nonnegative=out['dense']['net']>=0,
                     majority=sum(v['net']>0 for v in bc.values())>len(bc)/2,bootstrap_positive=ci[0]>0)
out['promotion_supported']=all(out['criteria'].values())
(O/'metrics.json').write_text(json.dumps(out,indent=2)+'\n')
(O/'records.json').write_text(json.dumps(records)+'\n')
print(json.dumps(out,indent=2),flush=True)
