import os,sys,json,pickle
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.modules['matplotlib']=None
import numpy as np
from sklearn.linear_model import Ridge
from pathlib import Path
root=Path('/private/tmp/qrt_research');z=np.load(root/'panels.npz');A=z['A'];G=np.nanmedian(A[:,:,41],0).astype(int);dates=z['dates'];pos={int(t[5:]):i for i,t in enumerate(dates)};chains=[[pos[d] for d in c] for c in pickle.load(open(root/'refined.pkl','rb'))['chains']]
part=json.load(open('work/v32_validation/partitions.json'));print('partition keys',list(part),flush=True)
def ids(key):
 v=part['partitions'][key]
 if isinstance(v,dict):v=v.get('chain_ids',v.get('chains'))
 return [i for c in v for i in chains[c]]
train=ids('train');dev=ids('dev');assert not set(train)&set(dev)
sd=np.nanstd(A[train,:,0],0);Y=A[:,:,42]/np.maximum(sd,1e-9)
out=[]
for g in range(1,5):
 target=G==g;features=~target
 tr=np.array([i for i in train if np.isfinite(Y[i,target]).sum()>=.9*target.sum() and np.isfinite(Y[i,features]).sum()>=.9*features.sum()]);va=np.array([i for i in dev if np.isfinite(Y[i,target]).sum()>=.9*target.sum() and np.isfinite(Y[i,features]).sum()>=.9*features.sum()])
 xt=np.nan_to_num(Y[tr][:,features]);xv=np.nan_to_num(Y[va][:,features]);yt=np.nan_to_num(Y[tr][:,target]);yv=Y[va][:,target];mask=np.isfinite(yv)
 # This is an optimistic diagnostic: true other-group targets are unavailable in production.
 for alpha in [10.,100.,1000.]:
  model=Ridge(alpha=alpha).fit(xt,yt);p=model.predict(xv);acc=float(np.mean((p[mask]>0)==(yv[mask]>0)));corr=float(np.corrcoef(p[mask],yv[mask])[0,1]);rec=dict(group=g,alpha=alpha,train_dates=len(tr),dev_dates=len(va),oracle_accuracy=acc,correlation=corr);out.append(rec);print(rec,flush=True)
Path('work/v32/crossgroup_oracle.json').write_text(json.dumps(out,indent=2)+'\n')
