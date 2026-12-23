"""Diagnostic only: inspect unlocked DEV labels and X-only TRAIN clocks."""
import sys,csv,json
sys.path.insert(0,'work/v32_bayes')
from bayes_reader import *
O=Path('work/v32_bayes');data=load_inputs(include_dev_targets=True);z=np.load('/private/tmp/qrt_research/panels.npz');ids=z['rid'];rows=pairs(data,'dev');out=[]

def corr(y,r):
 cc=[]
 for k in range(r.shape[1]):
  m=np.isfinite(y)&np.isfinite(r[:,k]);yy=y[m].astype(float);xx=r[m,k].astype(float);yy-=yy.mean();xx-=xx.mean();cc.append(yy@xx/(np.linalg.norm(yy)*np.linalg.norm(xx)+1e-15))
 return np.array(cc)

for i,j,g,lag,ci in rows:
 m=(data['G']==g)&data['M'][i]&data['M'][j]&np.isfinite(data['dev_y'][i]);Y=data['dev_y'][i][m]/data['sd'][m];R=data['R'][j,m];cc=corr(Y,R);best=int(cc.argmax())+1;sorted_cc=np.sort(cc);count_corr=float(cc[lag-1]) if lag<=20 else None
 out.append(dict(i=i,j=j,g=g,ci=ci,lag=lag,n=int(m.sum()),best_lag=best,best_corr=float(cc.max()),margin=float(sorted_cc[-1]-sorted_cc[-2]),count_corr=count_corr,calendar_hits=int(((R[:,lag-1]>0)==(Y>0)).sum()) if lag<=20 else None,best_hits=int(((R[:,best-1]>0)==(Y>0)).sum()),ret20_hits=int(((R[:,19]>0)==(Y>0)).sum()),momentum_hits=int(((data['R'][i,m,0]>0)==(Y>0)).sum())))

summary={}
for label,predicate in [('readable',lambda x:x['lag']<=20),('outside',lambda x:x['lag']==21)]:
 q=[r for r in out if predicate(r)];n=sum(r['n'] for r in q);strong=[r for r in q if r['best_corr']>.4 and r['margin']>.15];summary[label]=dict(pairs=len(q),n=n,strong_pairs=len(strong),mean_best_corr=float(np.mean([r['best_corr'] for r in q])),median_best_corr=float(np.median([r['best_corr'] for r in q])),best_lags={str(k):sum(r['best_lag']==k for r in strong) for k in range(1,21)},ret20_accuracy=sum(r['ret20_hits'] for r in q)/n,momentum_accuracy=sum(r['momentum_hits'] for r in q)/n,best_lag_accuracy=sum(r['best_hits'] for r in q)/n)
 if label=='readable':summary[label].update(calendar_accuracy=sum(r['calendar_hits'] for r in q)/n,agree_in_strong=sum(r['best_lag']==r['lag'] for r in strong)/max(len(strong),1),mean_count_corr=float(np.mean([r['count_corr'] for r in q])))
for ci in sorted({r['ci'] for r in out}):
 q=[r for r in out if r['ci']==ci];n=sum(r['n'] for r in q);rr=[r for r in q if r['lag']<=20];nn=sum(r['n'] for r in rr);summary[f'chain_{ci}']=dict(n=n,readable_n=nn,calendar_accuracy=sum(r['calendar_hits'] for r in rr)/nn if nn else None,lag_accuracy=sum(r['best_lag']==r['lag'] for r in rr)/max(len(rr),1),mean_count_corr=float(np.mean([r['count_corr'] for r in rr])) if rr else None)

# Independent orientation and target alignment audit against raw CSV, DEV only.
dev=set(data['dev_y']);wanted={int(ids[i,a]):(i,a) for i in dev for a in np.flatnonzero(data['M'][i])};ycount=0;ymax=0.;rcount=0;rmax=0.
for r in csv.DictReader(open('data/y_train_Ppwhaz8.csv')):
 key=int(r['ROW_ID'])
 if key not in wanted:continue
 i,a=wanted[key];raw=float(r.get('target',r.get('TARGET')));ymax=max(ymax,abs(raw-float(data['dev_y'][i][a])));ycount+=1
for r in csv.DictReader(open('data/X_train_9xQjqvZ.csv')):
 key=int(r['ROW_ID'])
 if key not in wanted:continue
 i,a=wanted[key]
 for lag in [1,2,19,20]:
  if r[f'RET_{lag}']:rmax=max(rmax,abs(float(r[f'RET_{lag}'])-float(data['R'][i,a,lag-1]*data['sd'][a])))
 rcount+=1
summary['raw_alignment']=dict(dev_y_checked=ycount,max_y_rounding_error=ymax,dev_x_checked=rcount,max_ret_rounding_error=rmax)
json.dump(out,open(O/'calendar_diagnostic_rows.json','w'),indent=2);json.dump(summary,open(O/'calendar_diagnostic_summary.json','w'),indent=2);print(json.dumps(summary,indent=2))
