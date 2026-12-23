import os,sys,pickle,json,warnings
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='1';sys.modules['matplotlib']=None
import numpy as np,lightgbm as lgb
from sklearn.model_selection import GroupKFold
warnings.filterwarnings('ignore')
ROOT='/private/tmp/qrt_research/';z=np.load(ROOT+'panels.npz');A=z['A'];G=np.nanmedian(A[:,:,41],axis=0).astype(int);pos={int(t[5:]):i for i,t in enumerate(z['dates'])};chains=pickle.load(open(ROOT+'refined.pkl','rb'))['chains'];sd=np.nanstd(A[:2522,:,0],axis=0);Rn=A[:,:,:20]/sd[None,:,None]
def feature(i,j,g):
 mask=(G==g)&np.isfinite(A[i,:,0])&np.isfinite(A[j,:,0]);x=Rn[i,mask,:5];y=Rn[j,mask,14:20];n=mask.sum()
 if n<20:return None
 def corr(x,y):
  x=np.nan_to_num(x);y=np.nan_to_num(y);x=(x-x.mean(0))/(x.std(0)+1e-9);y=(y-y.mean(0))/(y.std(0)+1e-9);return x.T@y/len(x)
 rr=corr(x,y);vv=corr(A[i,mask,21:25],A[j,mask,34:40]);u=np.log(A[i,mask,40]+1e-9);v=np.log(A[j,mask,40]+1e-9)
 return np.nan_to_num(np.r_[rr.ravel(),vv.ravel(),np.nanmean(u),np.nanmean(v),np.nanstd(u-v),g,n/70]).astype('float32')
rows=[];features=[];labels=[];margins=[]
for ci,c in enumerate(chains):
 for s in [18,19,20]:
  for k in range(0,len(c)-s,2):
   i=pos[c[k]];j=pos[c[k+s]]
   for g in range(1,5):
    f=feature(i,j,g)
    if f is None:continue
    mask=(G==g)&np.isfinite(A[i,:,42])&np.isfinite(A[j,:,0]);t=A[i,mask,42]/sd[mask];v=Rn[j,mask,14:20];t=(t-t.mean())/(t.std()+1e-9);v=(v-v.mean(0))/(v.std(0)+1e-9);cor=t@v/len(t);best=int(cor.argmax());sortedc=np.sort(cor)
    rows.append((i,j,g,s,ci));features.append(f);labels.append(best);margins.append((sortedc[-1],sortedc[-1]-sortedc[-2]))
F=np.array(features);labels=np.array(labels);rows=np.array(rows);margins=np.array(margins);clear=(margins[:,0]>.4)&(margins[:,1]>.15)
print('examples',len(rows),'clear',clear.mean(),'oracle lag equals expected on clear',np.mean(labels[clear]+15==rows[clear,3]),'label count',np.bincount(labels[clear],minlength=6),flush=True)
splits=list(GroupKFold(3).split(F,labels,rows[:,4]));oof=np.zeros((len(F),6));res=[]
for fold,(tr,va) in enumerate(splits):
 tr=tr[clear[tr]];model=lgb.LGBMClassifier(n_estimators=170,num_leaves=7,learning_rate=.04,min_child_samples=50,reg_lambda=20,verbosity=-1,n_jobs=1).fit(F[tr],labels[tr]);oof[va]=model.predict_proba(F[va]);print('fold',fold,'lag classification clear',np.mean(oof[va][clear[va]].argmax(1)==labels[va][clear[va]]),flush=True)
 for r,p in zip(rows[va],oof[va]):
  i,j,g,s,ci=r;mask=(G==g)&np.isfinite(A[i,:,42])&np.isfinite(A[j,:,0]);y=A[i,mask,42]>0;v=Rn[j,mask,14:20];baseline=Rn[j,mask,s-1]>0;hard=v[:,p.argmax()]>0;soft=np.tanh(5*v)@p>0;res.append((int(baseline.sum()),int((baseline==y).sum()),int((hard==y).sum()),int((soft==y).sum()),len(y),int(ci)))
res=np.array(res);print('ACCURACY baseline hard soft',res[:,1:4].sum(0)/res[:,4].sum(),flush=True)
np.savez(ROOT+'lag_validation.npz',rows=rows,labels=labels,clear=clear,oof=oof,res=res)
model=lgb.LGBMClassifier(n_estimators=170,num_leaves=7,learning_rate=.04,min_child_samples=50,reg_lambda=20,verbosity=-1,n_jobs=1).fit(F[clear],labels[clear]);model.booster_.save_model(ROOT+'group_lag_model.txt')
