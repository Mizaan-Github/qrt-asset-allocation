import sys,json,numpy as np
sys.path.insert(0,'work/v32_bayes')
from bayes_reader import load_inputs
d=load_inputs(include_dev_targets=True);rows=json.load(open('work/v32_bayes/calendar_diagnostic_rows.json'));rng=np.random.default_rng(30932);ci_of={i:ci for ci in d['part']['dev'] for i in d['chains'][ci]};pool=list(d['dev_y']);out=[]
def corr(y,r):
 cc=[]
 for k in range(20):
  ok=np.isfinite(y)&np.isfinite(r[:,k]);a=y[ok].astype(float);b=r[ok,k].astype(float);a-=a.mean();b-=b.mean();cc.append(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-15))
 return np.array(cc)
for r in rows:
 if r['lag']!=21:continue
 i,g=r['i'],r['g'];candidates=[j for j in pool if ci_of[j]!=r['ci'] and ((d['G']==g)&d['M'][i]&d['M'][j]).sum()>=20]
 if not candidates:continue
 j=int(rng.choice(candidates));m=(d['G']==g)&d['M'][i]&d['M'][j]&np.isfinite(d['dev_y'][i]);y=d['dev_y'][i][m]/d['sd'][m];R=d['R'][j,m];cc=corr(y,R);v=np.sort(cc)
 out.append(dict(i=i,j=j,g=g,best=float(cc.max()),lag=int(cc.argmax()+1),clear=bool(v[-1]>.4 and v[-1]-v[-2]>.15)))
result=dict(n=len(out),random_other_chain_mean_best_corr=float(np.mean([r['best'] for r in out])),random_other_chain_median_best_corr=float(np.median([r['best'] for r in out])),random_other_chain_clear_fraction=float(np.mean([r['clear'] for r in out])),actual_outside_mean_best_corr=float(np.mean([r['best_corr'] for r in rows if r['lag']==21])),actual_outside_clear_fraction=float(np.mean([r['best_corr']>.4 and r['margin']>.15 for r in rows if r['lag']==21])),readable_strong_lag_errors=[r for r in rows if r['lag']<=20 and r['best_corr']>.4 and r['margin']>.15 and r['lag']!=r['best_lag']])
json.dump(result,open('work/v32_bayes/null_lag_diagnostic.json','w'),indent=2);print(json.dumps(result,indent=2))
