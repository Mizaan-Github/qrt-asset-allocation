import os,sys,pickle,json,warnings
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='1';sys.modules['matplotlib']=None
import numpy as np,lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.optimize import linear_sum_assignment
warnings.filterwarnings('ignore')
ROOT='/private/tmp/qrt_research/';z=np.load(ROOT+'panels.npz');A=z['A'];dates=z['dates'];G=np.nanmedian(A[:,:,41],axis=0).astype(int);pos={int(t[5:]):i for i,t in enumerate(dates)};chains=pickle.load(open(ROOT+'refined.pkl','rb'))['chains'];chains=[[pos[d] for d in c] for c in chains];sd=np.nanstd(A[:2522,:,0],axis=0);Rn=A[:,:,:20]/sd[None,:,None];V=A[:,:,20:40];mask=np.isfinite(A[:,:,0]);cnt=mask.sum(1);T=np.log(A[:,:,40]+1e-9);T=(T-np.nanmean(T[:2522],axis=0))/(np.nanstd(T[:2522],axis=0)+1e-9)

def features(pairs):
 out=[]
 for i,j in pairs:
  ff=[]
  for g in range(1,5):
   m=(G==g)&mask[i]&mask[j];n=m.sum()
   if n<20:ff.extend([0]*93);continue
   x=Rn[i,m,:5];y=Rn[j,m,14:20];x=(x-x.mean(0))/(x.std(0)+1e-9);y=(y-y.mean(0))/(y.std(0)+1e-9);rr=x.T@y/n
   # Shared-day diagonals corresponding to each possible lag, with varying overlap lengths.
   diag=[np.mean([rr[k,s+k-14] for k in range(20-s) if s+k>=14]) for s in range(15,20)]
   u=np.nan_to_num(V[i,m]);v=np.nan_to_num(V[j,m]);u=(u-u.mean(0))/(u.std(0)+1e-9);v=(v-v.mean(0))/(v.std(0)+1e-9);vv=u[:,:6].T@v[:,12:20]/n
   t=T[i,m];w=T[j,m];tc=np.corrcoef(t,w)[0,1];ff.extend(np.nan_to_num(np.r_[rr.ravel(),diag,max(diag),vv.ravel(),tc,np.mean(abs(t-w)),np.std(t-w),np.nanmean(u[:,:5]),np.nanmean(v[:,-5:]),np.mean(t),np.mean(w),n/70,1]))
  out.append(ff)
 return np.array(out,np.float32)

rng=np.random.default_rng(972);valch=[c for k,c in enumerate(chains) if k%3==0];trainch=[c for k,c in enumerate(chains) if k%3!=0];training=np.array([d for c in trainch for d in c]);positive=[]
for c in trainch:
 for s in [18,19,20]:
  positive.extend((c[k],c[k+s]) for k in range(0,len(c)-s,2) if cnt[c[k]]>=260 and cnt[c[k+s]]>=260)
pool=training[cnt[training]>=260];negative=[]
for i,j in positive:
 negative.extend((i,int(k)) for k in rng.choice(pool,18) if k!=i and k!=j);negative.append((j,i))
print('full-universe pairs',len(positive),len(negative),flush=True);F=features(positive+negative);print('features',F.shape,flush=True);y=np.r_[np.ones(len(positive)),np.zeros(len(negative))]
sc=StandardScaler().fit(F);lr=LogisticRegression(C=.01,max_iter=200,n_jobs=1).fit(sc.transform(F),y);lm=lgb.LGBMClassifier(n_estimators=280,num_leaves=7,learning_rate=.04,min_child_samples=50,reg_lambda=10,verbosity=-1,n_jobs=1).fit(F,y)
results=[]
for trial in range(4):
 selected=[];truth={}
 for c in valch:
  p=int(rng.integers(0,min(15,len(c))));seq=[]
  while p<len(c):seq.append(c[p]);p+=int(rng.choice([18,19,20],p=[.05,.35,.6]))
  truth.update((i,j) for i,j in zip(seq[:-1],seq[1:]) if cnt[i]>=260 and cnt[j]>=260);selected.extend(d for d in seq if cnt[d]>=260)
 selected=list(dict.fromkeys(selected));ix={d:k for k,d in enumerate(selected)};n=len(selected)
 if n<2:continue
 fv=features([(i,j) for i in selected for j in selected]);sl=lr.decision_function(sc.transform(fv)).reshape(n,n);sg=lm.predict(fv,raw_score=True).reshape(n,n)
 print('test',trial,n,'dates',len(truth),'links',flush=True)
 for name,ss in [('linear',sl),('nonlinear',sg),('blend',(sl+sg)/2)]:
  np.fill_diagonal(ss,-1e5);_,b=linear_sum_assignment(-ss);acc=np.mean([selected[b[ix[i]]]==j for i,j in truth.items()]);print(name,acc,flush=True);results.append([trial,name,float(acc),len(truth)])
te=range(2522,len(A));ft=features([(i,j) for i in te for j in te]);sl=lr.decision_function(sc.transform(ft)).reshape(120,120);sg=lm.predict(ft,raw_score=True).reshape(120,120);ss=(sl+sg)/2;np.fill_diagonal(ss,-1e5);_,b=linear_sum_assignment(-ss);np.save(ROOT+'hard_map.npy',b);np.save(ROOT+'hard_scores.npy',np.stack([sl,sg]));json.dump(results,open(ROOT+'hard_validation.json','w'));print('test map saved',flush=True)
