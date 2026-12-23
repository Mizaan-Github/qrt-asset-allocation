"""Reader trained with X-only active-day clocks; v32 final labels remain closed."""
import os,sys,json,pickle
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';sys.modules['matplotlib']=None
import numpy as np,lightgbm as lgb
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
ROOT=Path('/private/tmp/qrt_research');OUT=Path('work/v32');OUT.mkdir(exist_ok=True)
z=np.load(ROOT/'panels.npz');A=z['A'];G=np.nanmedian(A[:,:,41],0).astype(int);dates=z['dates'];pos={int(t[5:]):i for i,t in enumerate(dates)};chains=[[pos[d] for d in c] for c in pickle.load(open(ROOT/'refined.pkl','rb'))['chains']]
part=json.load(open('work/v32_validation/partitions.json'))['partitions'];M=np.isfinite(A[:,:,0]);present=np.array([M[:,G==g].sum(1)>=20 for g in range(1,5)]).T
train_dates=[i for ci in part['train'] for i in chains[ci]];sd=np.nanstd(A[train_dates,:,0],0);Rn=A[:,:,:20]/np.maximum(sd[None,:,None],1e-9)

def corr(x,y):
 x=np.nan_to_num(x);y=np.nan_to_num(y);x-=x.mean(0);y-=y.mean(0);x/=x.std(0)+1e-9;y/=y.std(0)+1e-9;return x.T@y/max(len(x),1)

def features(i,j,g):
 m=(G==g)&M[i]&M[j]
 if m.sum()<20:return None
 r=corr(Rn[i,m,:8].astype(float),Rn[j,m,11:20].astype(float));v=corr(A[i,m,21:29].astype(float),A[j,m,31:40].astype(float));u=np.log(A[i,m,40]+1e-9);w=np.log(A[j,m,40]+1e-9)
 # Weekly mask state and relative within-window volume profiles, not date IDs.
 more=[]
 for k in [i,j]:
  vv=A[k,m,20:40].astype(float);miss=np.isfinite(vv).mean(0);p=np.nanmean(abs(vv),0);p=np.nan_to_num(p)/(np.nanmedian(p)+1e-9)
  more.extend(miss);more.extend(np.log1p(p))
 return np.nan_to_num(np.r_[r.ravel(),v.ravel(),u.mean(),w.mean(),np.std(u-w),g,m.sum()/70,present[i],present[j],more]).astype(np.float32)

def rows_for(which,step=21):
 rows=[]
 path='work/v32_validation/train_pairs.json' if which=='train' else f'work/v32_validation/{which}/all_pairs.json'
 for r in json.load(open(path)):
  i,j,ci=r['source'],r['successor'],r['chain']
  for g in range(1,5):
   if not present[i,g-1] or not present[j,g-1]:continue
   lag=r['active_lags'][g-1]
   if lag>=13:rows.append([i,j,g,lag,ci])
 return np.array(rows,dtype=int)

def fit(trainrows):
 X=np.array([features(i,j,g) for i,j,g,k,ci in trainrows]);y=trainrows[:,3]
 model=lgb.LGBMClassifier(n_estimators=200,num_leaves=7,learning_rate=.04,min_child_samples=40,reg_lambda=25,verbosity=-1,n_jobs=1).fit(X,y)
 return model

def probabilities(model,X):
 p=np.zeros((len(X),9));p[:,model.classes_.astype(int)-13]=model.predict_proba(X);return p

def evaluate(rows,probs):
 records=[]
 for row,p in zip(rows,probs):
  i,j,g,k,ci=row;m=(G==g)&M[i]&M[j]&np.isfinite(A[i,:,42]);y=A[i,m,42]>0;r=Rn[j,m,12:20];past=Rn[i,m,0]
  # A small fallback contribution reflects weak directional predictability.
  soft=np.tanh(5*r)@p[:8]
  hardk=13+p.argmax();hard=r[:,hardk-13] if hardk<=20 else past
  oracle=Rn[j,m,k-1] if k<=20 else past
  vals=[r[:,-1],soft,hard,oracle]
  records.append([ci,g,k,len(y),*[int(((v>0)==y).sum()) for v in vals],int(p.argmax()+13==k)])
 return np.array(records)

if __name__=='__main__':
 tr=rows_for('train');dv=rows_for('dev');print('TRAIN/DEV',len(tr),len(dv),dict(zip(*np.unique(tr[:,3],return_counts=True))),flush=True)
 model=fit(tr);pickle.dump(dict(model=model,sd=sd,partition=part),open(OUT/'active_reader.pkl','wb'));X=np.array([features(i,j,g) for i,j,g,k,ci in dv]);pp=probabilities(model,X);res=evaluate(dv,pp);np.savez(OUT/'active_reader_dev.npz',rows=dv,p=pp,res=res)
 print('ACC ret20 soft hard oracle',res[:,4:8].sum(0)/res[:,3].sum(),'lag',res[:,-1].mean(),flush=True)
 for g in range(1,5):
  a=res[res[:,1]==g];print('GROUP',g,a[:,4:8].sum(0)/a[:,3].sum(),'lag',a[:,-1].mean(),flush=True)
