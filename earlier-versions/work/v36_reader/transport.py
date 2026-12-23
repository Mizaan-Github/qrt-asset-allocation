"""One fixed X-only local overlap transport. TRAIN/DEV labels only evaluate.
Never select Y-defined correct pairs; never read v32 final metrics or targets.
"""
import os,sys,json,pickle,hashlib
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
sys.modules['matplotlib']=None
from pathlib import Path
import numpy as np
OUT=Path('work/v36_reader');OUT.mkdir(exist_ok=True)
POLICY={'method':'X-only ridge transport of identity residual on common days',
 'regularization':1.0,'mix':1.0,'lag_range':[13,19],
 'formula':'r + (U-V) @ solve(V.T@V + n*I, V.T@r)',
 'scaling':'per-allocation source-RET1 standard deviation from TRAIN dates',
 'evaluation':['train','dev'],'dev_rules':'single fixed candidate; no threshold/group/hyperparameter tuning',
 'preserve_lag20':True,'source_targets_used_for_fitting':False,
 'limitations':'Known successor is oracle; inferred lag uses TRAIN-only frozen legacy models. Historical DEV exposure.'}
(OUT/'policy.json').write_text(json.dumps(POLICY,indent=2))
sys.path[:0]=['work/v32','work/v32_bayes']
print('loading libraries and panels',flush=True)
import compare_readers as cr
A=cr.A;R=cr.Rn;M=cr.M;G=cr.G;part=cr.part
print('loaded panels',flush=True)
models=pickle.load(open('work/v32/legacy_train_models.pkl','rb'))
# Reconstruct whitening using frozen TRAIN covariance only; fitting function is not called.
trans=pickle.load(open('work/v32/legacy_transform.pkl','rb'))['Btrans'];B={}
for g in range(1,5):
 r=R[:,G==g,:].transpose(0,2,1).astype(float);r-=np.nanmean(r,axis=2,keepdims=True);r=np.nan_to_num(r)@trans[g];r-=r.mean(2,keepdims=True);r/=np.linalg.norm(r,axis=2,keepdims=True)+1e-12;B[g]=r
edges=json.load(open('work/v32_bayes/overlap_clock_edges.json'))
changes=[e for e in edges if e['sure'] and e['shift']!=1]
positions={ci:{d:k for k,d in enumerate(c)} for ci,c in enumerate(cr.chains) if ci in part['train']+part['dev']}
def correct_lag(row,g):
 i,j,ci=row['source'],row['successor'],row['chain'];pos=positions[ci]
 return row['active_lags'][g-1]+sum(e['shift']-1 for e in changes if e['ci']==ci and e['g']==g and pos[i]<pos[e['j']]<=pos[j])
def transport(i,j,g,L):
 m=(G==g)&M[i]&M[j];r=R[j,m,L-1].astype(float)
 if not 13<=L<=19:return m,r
 # V and U describe exactly the same historical trading days.
 U=R[i,m,:20-L].astype(float);V=R[j,m,L:].astype(float)
 U=np.nan_to_num(U);V=np.nan_to_num(V);r=np.nan_to_num(r)
 delta=(U-V)@np.linalg.solve(V.T@V+len(r)*np.eye(20-L),V.T@r)
 return m,r+delta

def stat(rows):
 n=sum(r['n'] for r in rows);h=np.sum([r['hits'] for r in rows],axis=0);ch=np.sum([r['changed'] for r in rows],axis=0)
 return dict(n=int(n),pairs=len(rows),accuracy=(h/max(n,1)).tolist(),hits=h.tolist(),changed=ch.tolist(),net_gain=[int(h[1]-h[0]),int(h[3]-h[2])])
allmetrics={}
for role in ['train','dev']:
 bank=json.load(open('work/v32_validation/train_pairs.json' if role=='train' else 'work/v32_validation/dev/all_pairs.json'))
 records=[];preds={k:np.zeros((len(bank),278),np.float32) for k in ['oracle_base','oracle_transport','inferred_base','inferred_transport']}
 for ix,row in enumerate(bank):
  i,j,ci=row['source'],row['successor'],row['chain'];assert ci in part[role]
  for k in preds:preds[k][ix]=np.nan_to_num(R[i,:,0])
  for g in range(1,5):
   m=(G==g)&M[i]&M[j]
   if m.sum()<20:continue
   L=correct_lag(row,g);p=cr.legacy_probability(i,j,g,models,B);Lhat=13+int(np.argmax(p))
   mb,vb=transport(i,j,g,Lhat);preds['inferred_base'][ix,m]=R[j,m,Lhat-1];preds['inferred_transport'][ix,m]=vb
   if 1<=L<=20:
    mt,vt=transport(i,j,g,L);preds['oracle_base'][ix,m]=R[j,m,L-1];preds['oracle_transport'][ix,m]=vt
   # Targets are touched only here, after all candidate margins are constructed.
   mm=m&np.isfinite(A[i,:,42]);y=A[i,mm,42]>0;vals=[preds[k][ix,mm]>0 for k in preds]
   rec=dict(source=int(i),successor=int(j),chain=int(ci),group=g,lag=int(L),inferred_lag=Lhat,dense=bool(M[i].sum()>=250),n=int(mm.sum()),hits=[int((v==y).sum()) for v in vals],changed=[int((vals[0]!=vals[1]).sum()),int((vals[2]!=vals[3]).sum())]);records.append(rec)
 metrics={'order':list(preds),'all':stat(records),'overlap_true_lag':stat([r for r in records if 13<=r['lag']<=19]),'dense':stat([r for r in records if r['dense']]),'by_group':{str(g):stat([r for r in records if r['group']==g]) for g in range(1,5)},'by_chain':{str(ci):stat([r for r in records if r['chain']==ci]) for ci in sorted({r['chain'] for r in records})}}
 rng=np.random.default_rng(36036);ch=metrics['by_chain'];cv=np.array([[v['n'],*v['net_gain']] for v in ch.values()]);bs=[]
 for _ in range(10000):
  s=cv[rng.integers(len(cv),size=len(cv))].sum(0);bs.append(s[1:]/s[0])
 metrics['gain_chain_bootstrap95']=np.quantile(bs,[.025,.975],axis=0).T.tolist()
 for name,pred in preds.items():np.savez_compressed(OUT/f'{role}_{name}.npz',all_pairs=pred)
 (OUT/f'{role}_records.json').write_text(json.dumps(records));(OUT/f'{role}_metrics.json').write_text(json.dumps(metrics,indent=2));allmetrics[role]=metrics
 print(role,json.dumps(metrics,indent=2),flush=True)
(OUT/'metrics.json').write_text(json.dumps(allmetrics,indent=2))
