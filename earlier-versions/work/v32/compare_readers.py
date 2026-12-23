from active_reader import *
sys.path.insert(0,'work/v32_bayes')
from bayes_reader import BayesianLagReader
import warnings
warnings.filterwarnings('ignore')
src=open(ROOT/'group_lags.py').read();exec(src[src.index('def feature('):src.index('rows=[]')])

def whitening():
 B={};trans={}
 for g in range(1,5):
  x=Rn[train_dates][:,G==g,0].astype(float);x=x[np.isfinite(x).sum(1)>=60];x-=np.nanmean(x,axis=1,keepdims=True);x=np.nan_to_num(x);c=np.cov(x,rowvar=False);c=.9*c+.1*np.trace(c)/len(c)*np.eye(len(c));e,u=np.linalg.eigh(c);tr=(u/np.sqrt(np.maximum(e,1e-8)))@u.T;trans[g]=tr
  r=Rn[:,G==g,:].transpose(0,2,1).astype(float);r-=np.nanmean(r,axis=2,keepdims=True);r=np.nan_to_num(r)@tr;r-=r.mean(2,keepdims=True);r/=np.linalg.norm(r,axis=2,keepdims=True)+1e-12;B[g]=r
 return B,trans

def augmented(i,j,g,B):
 f=feature(i,j,g)
 if f is None:return None
 n=int(((G==g)&M[i]&M[j]).sum());white=(B[g][i,:5]@B[g][j,14:20].T).ravel() if n>=60 else np.zeros(30)
 return np.r_[f,white]

def with_volume(i,j,g,B):
 f=augmented(i,j,g,B)
 if f is None:return None
 m=(G==g)&M[i]&M[j];v=corr(A[i,m,21:40].astype(float),A[j,m,21:40].astype(float));extra=np.array([np.diagonal(v,k).mean() for k in range(-18,19)]);return np.r_[f,extra]

def legacy_fit(B):
 path=OUT/'legacy_train_models.pkl'
 if path.exists():return pickle.load(open(path,'rb'))
 ev=np.load(ROOT/'lag_validation.npz');keep=np.isin(ev['rows'][:,4],part['train'])&ev['clear'];rows=ev['rows'][keep];y=ev['labels'][keep]
 params=dict(num_leaves=7,learning_rate=.04,min_child_samples=50,reg_lambda=20,verbosity=-1,n_jobs=1)
 out=[]
 for count,fn in [(170,lambda i,j,g:feature(i,j,g)),(170,lambda i,j,g:augmented(i,j,g,B)),(300,lambda i,j,g:with_volume(i,j,g,B))]:
  F=np.array([fn(i,j,g) for i,j,g,s,ci in rows]);out.append(lgb.LGBMClassifier(n_estimators=count,**params).fit(F,y))
 pickle.dump(out,open(path,'wb'));return out

def legacy_probability(i,j,g,models,B):
 if g in [1,3]:p=models[1].predict_proba(augmented(i,j,g,B)[None])[0]
 else:p=.5*models[0].predict_proba(feature(i,j,g)[None])[0]+.5*models[2].predict_proba(with_volume(i,j,g,B)[None])[0]
 return np.r_[0.,0.,p,0.]

def setup():
 B,trans=whitening();old=legacy_fit(B);tr=rows_for('train');model=fit(tr);pickle.dump(dict(model=model,sd=sd,partition=part),open(OUT/'active_reader.pkl','wb'));bayes=BayesianLagReader.load('work/v32_bayes/bayes_model.json')
 return B,trans,old,model,bayes

def make_predictions(role,ctx,tag=''):
 B,trans,old,model,bayes=ctx;bank=json.load(open(f'work/v32_validation/{role}/all_pairs.json'));names=['legacy','active','bayes','active_bayes','legacy_bayes'];pred={n:np.zeros((len(bank),278)) for n in names};records=[]
 for rowno,row in enumerate(bank):
  i,j,ci=row['source'],row['successor'],row['chain']
  for name in names:pred[name][rowno]=np.nan_to_num(Rn[i,:,0])
  for g in range(1,5):
   m=(G==g)&M[i]&M[j];ff=features(i,j,g)
   if ff is None:continue
   pa=probabilities(model,ff[None])[0];pb=bayes.predict_proba(i,j,g);pl=legacy_probability(i,j,g,old,B)
   # Renormalize readable states before pooling readers; null contributes no fabricated sign.
   norm=lambda p:p[:8]/max(p[:8].sum(),1e-12)
   pp=[norm(pl),norm(pa),norm(pb),.5*norm(pa)+.5*norm(pb),.5*norm(pl)+.5*norm(pb)]
   v=np.tanh(5*Rn[j,m,12:20])
   for name,p in zip(names,pp):pred[name][rowno,m]=v@p
   if role=='dev':
    mm=m&np.isfinite(A[i,:,42]);y=A[i,mm,42]>0;records.append([ci,g,row['active_lags'][g-1],int(M[i].sum()>=250),len(y),*[int(((pred[n][rowno,mm]>0)==y).sum()) for n in names]])
 for name in names:np.savez(OUT/f'{role}{tag}_{name}_predictions.npz',all_pairs=pred[name])
 if records:
  r=np.array(records);np.save(OUT/f'dev{tag}_reader_comparison.npy',r);print('ORDER',names,flush=True);print('ALL',r[:,5:].sum(0)/r[:,4].sum(),flush=True)
  for g in range(1,5):
   q=r[r[:,1]==g];print('GROUP',g,q[:,5:].sum(0)/q[:,4].sum(),flush=True)
  for ci in np.unique(r[:,0]):
   q=r[r[:,0]==ci];print('CHAIN',ci,q[:,5:].sum(0)/q[:,4].sum(),flush=True)
 return pred

if __name__=='__main__':
 ctx=setup();pickle.dump(dict(Btrans=ctx[1]),open(OUT/'legacy_transform.pkl','wb'));make_predictions('dev',ctx)
