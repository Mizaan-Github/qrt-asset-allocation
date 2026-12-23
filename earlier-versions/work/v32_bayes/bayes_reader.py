"""Small generative lag reader. All lag supervision comes from X-active-day counts.

Call model = BayesianLagReader.load(path); model.predict_proba(i,j,g).
Indices i,j are zero-based global panel dates. Returned columns are lags13..21.
No final-partition target is selected or used anywhere in this file.
"""
import os,json,pickle,hashlib
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

HERE=Path('work/v32_bayes');LAGS=np.arange(13,22)

def load_inputs(include_dev_targets=False):
 z=np.load('/private/tmp/qrt_research/panels.npz');A=z['A'];ch=[[int(d)-1 for d in c] for c in pickle.load(open('work/v25/refined.pkl','rb'))['chains']]
 part=json.load(open('work/v32_validation/partitions.json'))['partitions'];train_dates=np.array(sorted({d for ci in part['train'] for d in ch[ci]}));dev_dates=np.array(sorted({d for ci in part['dev'] for d in ch[ci]}))
 G=np.nanmedian(A[train_dates,:,41],axis=0).astype(int);sd=np.nanstd(A[train_dates,:,0],axis=0);sd=np.maximum(sd,1e-10);R=A[:,:,:20].copy()/sd[None,:,None];M=np.isfinite(R[:,:,0]);active=np.array([np.sum(M[:,G==g],axis=1)>=20 for g in range(1,5)]).T
 # Select targets only at explicitly unlocked development dates.
 dev_y={int(i):A[i,:,42].copy() for i in dev_dates} if include_dev_targets else {}
 return dict(R=R,M=M,G=G,sd=sd,chains=ch,part=part,active=active,dev_y=dev_y)

def pairs(data,partition,dense_only=True):
 out=[]
 for ci in data['part'][partition]:
  c=data['chains'][ci]
  for k in range(len(c)-21):
   i,j=c[k],c[k+21]
   if dense_only and data['M'][i].sum()<250:continue
   for g in range(1,5):
    m=(data['G']==g)&data['M'][i]&data['M'][j]
    if m.sum()<20:continue
    lag=int(data['active'][c[k+1:k+22],g-1].sum())
    if 13<=lag<=21:out.append((i,j,g,lag,ci))
 return out

def features(data,i,j,g):
 m=(data['G']==g)&data['M'][i]&data['M'][j];x=data['R'][i,m,:7].astype(float);y=data['R'][j,m,13:].astype(float)
 if len(x)<20:return np.zeros(7)
 x-=x.mean(0);y-=y.mean(0);x/=np.sqrt((x*x).sum(0))+1e-12;y/=np.sqrt((y*y).sum(0))+1e-12;cc=x.T@y
 return np.array([np.arctanh(np.clip(np.diagonal(cc,offset=k-13)[:20-k],-.98,.98)).mean() for k in range(13,20)])

class BayesianLagReader:
 def __init__(self,params,data=None):self.params=params;self.data=load_inputs() if data is None else data
 @classmethod
 def fit(cls,data,training_rows=None):
  rows=pairs(data,'train') if training_rows is None else training_rows
  assert all(r[4] in data['part']['train'] for r in rows)
  assert all(13<=r[3]<=21 for r in rows)
  F=np.array([features(data,i,j,g) for i,j,g,l,c in rows]);rows=np.array(rows,int);p={};global_counts=np.bincount(rows[:,3]-13,minlength=9).astype(float);global_prior=(global_counts+2)/(global_counts.sum()+18);positive_rows=np.flatnonzero(rows[:,3]<=19);pooled_positive=F[positive_rows,rows[positive_rows,3]-13]
  for g in range(1,5):
   gm=rows[:,2]==g;counts=np.bincount(rows[gm,3]-13,minlength=9).astype(float);prior=(counts+18*global_prior)/(counts.sum()+18);mu=np.zeros((7,2));var=np.zeros((7,2));ns=np.zeros((7,2),int)
   for k in range(7):
    for truth in [0,1]:
     allmask=(rows[:,3]==k+13) if truth else (rows[:,3]!=k+13);global_values=F[allmask,k];global_values=global_values if len(global_values) else pooled_positive;local=F[allmask&gm,k];n=len(local);tau=20.;mean=(local.sum()+tau*global_values.mean())/(n+tau);second=((local*local).sum()+tau*np.mean(global_values*global_values))/(n+tau);mu[k,truth]=mean;var[k,truth]=max(second-mean*mean,.0025);ns[k,truth]=n
   p[g]=dict(prior=prior.tolist(),mean=mu.tolist(),variance=var.tolist(),count=ns.tolist(),train_pairs=int(gm.sum()))
  params=dict(lags=LAGS.tolist(),method='Gaussian mean Fisher overlap LLR + Dirichlet-smoothed group active-day prior',dense_source_min_allocations=250,train_pairs=len(rows),partitions_sha256=hashlib.sha256(Path('work/v32_validation/partitions.json').read_bytes()).hexdigest(),sd=data['sd'].tolist(),groups=p)
  return cls(params,data)
 def predict_proba(self,i,j,g,temperature=1.):
  d=self.params['groups'][str(g)] if str(g) in self.params['groups'] else self.params['groups'][g];f=features(self.data,i,j,g);mean=np.array(d['mean']);var=np.array(d['variance']);ll=-.5*np.log(var)-.5*(f[:,None]-mean)**2/var;score=np.log(np.maximum(np.array(d['prior']),1e-9));score[:7]+=(ll[:,1]-ll[:,0])/temperature;score-=score.max();p=np.exp(score);return p/p.sum()
 def save(self,path):json.dump(self.params,open(path,'w'),indent=2)
 @classmethod
 def load(cls,path,data=None):return cls(json.load(open(path)),data)

def evaluate():
 data=load_inputs(include_dev_targets=True);model=BayesianLagReader.fit(data);model.save(HERE/'bayes_model.json');out=[];rows=pairs(data,'dev')
 for i,j,g,lag,ci in rows:
  m=(data['G']==g)&data['M'][i]&data['M'][j]&np.isfinite(data['dev_y'][i]);y=data['dev_y'][i][m]>0;R=data['R'][j,m];fallback=np.tanh(5*data['R'][i,m,0]);source_sign=data['R'][i,m,0]>0;oracle=R[:,lag-1]>0 if lag<=20 else source_sign
  values=[R[:,19]>0,source_sign,oracle];lagpred=[]
  for temp in [1.,2.]:
   p=model.predict_proba(i,j,g,temp);read=np.c_[np.tanh(5*R[:,12:20]),np.zeros(len(y))]@p;values.append(read>0);lagpred.append(int(LAGS[p.argmax()]))
  pp=model.predict_proba(i,j,g);predlag=int(LAGS[pp.argmax()]);values.append(R[:,predlag-1]>0 if predlag<=20 else source_sign)
  out.append(dict(i=i,j=j,g=g,lag=lag,ci=ci,n=int(m.sum()),hits=[int((v==y).sum()) for v in values],lagpred=lagpred))
 summary={}
 for g in range(5):
  q=[r for r in out if g==0 or r['g']==g];n=sum(r['n'] for r in q);summary[g]=dict(n=n,pairs=len(q),accuracy=(np.array([r['hits'] for r in q]).sum(0)/n).tolist(),lag_accuracy=[float(np.mean([r['lagpred'][k]==r['lag'] for r in q])) for k in range(2)],counts={str(k):int(sum(r['lag']==k for r in q)) for k in LAGS})
 result=dict(order=['always_RET20','source_momentum','calendar_oracle_with_momentum_when21','bayes_soft_T1_null_abstains','bayes_soft_T2_null_abstains','bayes_hard_T1_momentum_when21'],summary=summary)
 json.dump(result,open(HERE/'dev_metrics.json','w'),indent=2);json.dump(out,open(HERE/'dev_rows.json','w'),indent=2);print(json.dumps(result,indent=2))

if __name__=='__main__':evaluate()
