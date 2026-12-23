import os,sys,pickle,json,warnings,time
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='1';sys.modules['matplotlib']=None
import numpy as np,lightgbm as lgb
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
ROOT='/private/tmp/qrt_research/'
z=np.load(ROOT+'panels.npz');A=z['A'];dates=z['dates'];G=np.nanmedian(A[:,:,41],axis=0).astype(int);pos={int(t[5:]):i for i,t in enumerate(dates)};chains=pickle.load(open(ROOT+'refined.pkl','rb'))['chains'];chains=[[pos[d] for d in c] for c in chains]
V=A[:,:,20:40].astype(float);R=A[:,:,:20].astype(float);M=np.isfinite(A[:,:,0]);T=np.log(A[:,:,40]+1e-9);T=(T-np.nanmean(T[:2522],axis=0))/(np.nanstd(T[:2522],axis=0)+1e-9)
# Columns retain group information. Exact intersection masks prevent size artifacts.
def corr(x,y):
 px=np.isfinite(x).astype(float);py=np.isfinite(y).astype(float);x=np.nan_to_num(x);y=np.nan_to_num(y);n=np.maximum(px.T@py,1);sx=x.T@py;sy=px.T@y;varx=(x*x).T@py-sx*sx/n;vary=px.T@(y*y)-sy*sy/n
 return np.nan_to_num((x.T@y-sx*sy/n)/np.sqrt(np.maximum(varx*vary,1e-20)))
def features(pairs):
 out=np.zeros((len(pairs),5*418),np.float32)
 for k,(i,j) in enumerate(pairs):
  for g in range(5):
   mask=(np.ones(len(G),bool) if g==0 else G==g)&M[i]&M[j];n=mask.sum()
   if n<5:continue
   vv=corr(V[i,mask],V[j,mask]);rr=corr(R[i,mask,:3],R[j,mask,17:20]);t=T[i,mask];u=T[j,mask];tc=np.corrcoef(t,u)[0,1]
   out[k,g*418:(g+1)*418]=np.nan_to_num(np.r_[vv.ravel(),rr.ravel(),tc,np.mean((t-u)**2),np.mean(abs(t-u)),np.mean(t),np.mean(u),np.std(t),np.std(u),n/70,np.mean(np.isfinite(V[i,mask,0]))])
 return out

def baseline(F,n,W):
 vv=F[:,:400].reshape(-1,20,20);emp=vv.reshape(-1,400)@W.ravel();turn=F[:,409];bases=[]
 for s in [18,19,20]:
  seam=np.zeros(len(F));ws=0
  for k in range(20):
   for m in range(20):
    gap=s+k-m
    if gap in [1,2,3]:w={1:.634,2:.511,3:.455}[gap];seam+=w*vv[:,k,m];ws+=w
  bases.append(seam/ws)
 shared18=.5*(F[:,401]+F[:,405])-.22;shared19=F[:,402]-.38
 out=[]
 for k in range(3):out.append(bases[k]/(np.std(bases[2])+1e-9)+1.5*emp/(np.std(emp)+1e-9)+.6*turn/(np.std(turn)+1e-9)+4*([shared18,shared19,np.zeros(len(F))][k]))
 return np.max(out,axis=0).reshape(n,n)

rng=np.random.default_rng(20926);results=[]
for fold in range(3):
 trainch=[c for k,c in enumerate(chains) if k%3!=fold];valch=[c for k,c in enumerate(chains) if k%3==fold];train_dates=np.array([d for c in trainch for d in c]);positive=[];shifts=[]
 for c in trainch:
  for s in [18,19,20]:
   for j in range(0,len(c)-s,2):positive.append((c[j],c[j+s]));shifts.append(s)
 neg=[]
 for i,j in positive:
  neg.extend((i,int(rng.choice(train_dates))) for _ in range(5))
 pairs=positive+neg;labels=np.r_[np.ones(len(positive)),np.zeros(len(neg))];print('fold',fold,'pairs',len(pairs),flush=True);F=features(pairs)
 sc=StandardScaler().fit(F);lr=LogisticRegression(C=.003,max_iter=200,n_jobs=1).fit(sc.transform(F),labels)
 lm=lgb.LGBMClassifier(n_estimators=250,num_leaves=7,learning_rate=.04,min_child_samples=60,reg_lambda=15,verbosity=-1,n_jobs=1,force_col_wise=True).fit(F,labels)
 # Baseline empirical +20, +40 and reversed +20 template, from training chains only.
 pp=[(c[j],c[j+20]) for c in trainch for j in range(0,len(c)-20,3)];pp40=[(c[j],c[j+40]) for c in trainch for j in range(0,len(c)-40,3)]
 w=(features(pp)[:,:400].mean(0)-.5*features(pp40)[:,:400].mean(0)-.5*features([(j,i) for i,j in pp])[:,:400].mean(0)).reshape(20,20);w[abs(w)<.02]=0
 for trial in range(3):
  selected=[];truth={}
  for c in valch:
   p=int(rng.integers(0,min(15,len(c))));seq=[]
   while p<len(c):seq.append(c[p]);p+=int(rng.choice([18,19,20],p=[.05,.35,.6]))
   selected+=seq;truth.update(zip(seq[:-1],seq[1:]))
  selected=list(dict.fromkeys(selected));pv=[(i,j) for i in selected for j in selected];fv=features(pv);n=len(selected);ix={d:k for k,d in enumerate(selected)}
  scorelr=lr.decision_function(sc.transform(fv)).reshape(n,n);scoregb=lm.predict(fv,raw_score=True).reshape(n,n)
  mats=dict(reference=baseline(fv,n,w),linear_group=scorelr,nonlinear_group=scoregb,blend=.5*scorelr+.5*scoregb)
  print('validation',fold,trial,n,'dates',len(truth),'links',flush=True)
  for name,score in mats.items():
   np.fill_diagonal(score,-1e5);row,col=linear_sum_assignment(-score);hits=[selected[col[ix[i]]]==j for i,j in truth.items()];results.append(dict(fold=fold,trial=trial,name=name,correct=int(sum(hits)),n=len(hits)));print(name,round(np.mean(hits),4),flush=True)
 pickle.dump(dict(lr=lr,sc=sc,lm=lm,W=w),open(ROOT+f'matching_fold{fold}.pkl','wb'))
json.dump(results,open(ROOT+'matching_results.json','w'),indent=2)
print('TOTAL',[(name,sum(r['correct'] for r in results if r['name']==name)/sum(r['n'] for r in results if r['name']==name)) for name in mats],flush=True)
# Keep test scores from the three independent models, for stability assessment.
te=list(range(2522,len(A)));ft=features([(i,j) for i in te for j in te]);np.save(ROOT+'test_match_features.npy',ft);test=[]
for fold in range(3):
 model=pickle.load(open(ROOT+f'matching_fold{fold}.pkl','rb'));sl=model['lr'].decision_function(model['sc'].transform(ft)).reshape(120,120);sg=model['lm'].predict(ft,raw_score=True).reshape(120,120);test.append([sl,sg])
np.save(ROOT+'test_scores.npy',test)
