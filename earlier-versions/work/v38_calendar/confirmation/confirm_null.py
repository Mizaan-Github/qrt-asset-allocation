"""Identical first-half search accelerated by linear likelihood correlations.
Restricted to all-four-active groups; null shuffles both halves independently.
No target columns are read.
"""
import sys,json,itertools,time
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
from alignment import search_segment,permute_week_blocks,diagnostics,weekday
CAL=np.load(BASE/'calendars_krx.npz');sel=CAL['open'].any(axis=1)
DATES=CAL['dates'][sel];OPEN=CAL['open'][sel];WD=weekday(DATES);MAPS=list(itertools.permutations(range(4)))

def fast_search(s):
 assert s['active'].all()
 n=len(s['pulse']);cut=n//2;m=s['presence'][:cut];e=s['pulse'][:cut];ns=len(DATES)-n+1
 scores=np.empty((4,4,ns))
 for g in range(4):
  a=(~m[:,g]).astype(float)
  const=(a*np.log(.95)+(1-a)*np.log(.05)).sum()
  delta=a*(np.log(.02)-np.log(.95))+(1-a)*(np.log(.98)-np.log(.05))
  for c in range(4):scores[g,c]=const+np.correlate(OPEN[:,c].astype(float),delta,mode='valid')[:ns]
 ps=[]
 for phase in range(5):
  ph=(WD==phase).astype(float);sumph=np.correlate(ph,np.ones(cut),mode='valid')[:ns]
  correct=cut-e.sum()-sumph+2*np.correlate(ph,e.astype(float),mode='valid')[:ns]
  ps.append(.2*(correct*np.log(.85)+(cut-correct)*np.log(.15)))
 ps=np.array(ps).T
 best=None
 for mapping in MAPS:
  q=sum(scores[g,c] for g,c in enumerate(mapping))[:,None]+ps
  flat=np.flatnonzero(q.ravel()>=q.max()-1e-9)[0];start,phase=np.unravel_index(flat,q.shape);score=float(q[start,phase])
  if best is None or score>best['fit_score']+1e-9:
   best=dict(mapping=list(mapping),start=int(start),phase=int(phase),fit_score=score)
 start=best['start'];phase=best['phase'];pred=OPEN[:,best['mapping']]
 best['check']=diagnostics(s['presence'][cut:],s['pulse'][cut:],pred[start+cut:start+n],DATES[start+cut:start+n],s['active'],phase)
 return best

def main():
 metadata=json.loads((OUT/'segments.json').read_text());z=np.load(OUT/'segments.npz');rs=json.loads((OUT/'results.json').read_text())
 rows=[r for r in rs if r['alignment']['status']=='searched']
 assert len(rows)==3 and all(z[r['metadata']['key']+'_active'].all() for r in rows)
 (OUT/'null_policy.json').write_text(json.dumps(dict(draws=999,block_size=5,shuffling='Joint group/pulse five-session blocks independently inside each half, exactly alignment.py permute_week_blocks',search='All 24 mappings, all start dates, all five phases; accelerated exact algebra; first-half ranking only',statistic='Held-out closure TP-FP-FN; one-sided add-one p-value',family_size=6,alpha=.05,selection_correction='Full candidate search rerun in each draw; conservative Bonferroni over all six eligible confirmation segments including three skipped by prespecified low-closure rule',tie_rule='Likelihoods within 1e-9 tied; lexicographically earliest mapping,start,phase. Observed three winners verified unchanged. Original NumPy sort tie order unspecified.',seed=381000),indent=2))
 output=[]
 for j,r in enumerate(rows):
  key=r['metadata']['key'];s={k:z[key+'_'+k] for k in ['presence','pulse','active','date_ids']};expected=r['alignment']['candidates'][0];observed=fast_search(s)
  assert observed['mapping']==expected['mapping'] and observed['start']==expected['start'] and observed['phase']==expected['phase']
  assert abs(observed['fit_score']-expected['fit_score'])<1e-9 and observed['check']==expected['check']
  rng=np.random.default_rng(381000+j);null=[];t=time.time()
  for b in range(999):
   p=permute_week_blocks(s,rng);q=fast_search(p)
   if b<2:
    slow=search_segment(p,CAL['dates'],CAL['open'],top_k=1)['candidates'][0]
    assert abs(q['fit_score']-slow['fit_score'])<1e-9
    # Equal-likelihood candidates use canonical lexicographic tie-breaking.
    # Original np.argsort tie order was unspecified; maxima must be equal.
   ck=q['check'];null.append(ck['closure_tp']-ck['closure_fp']-ck['closure_fn'])
   if (b+1)%100==0:print(key,b+1,round(time.time()-t,1),flush=True)
  ck=observed['check'];stat=ck['closure_tp']-ck['closure_fp']-ck['closure_fn'];pval=(1+sum(x>=stat for x in null))/1000
  o=dict(key=key,statistic=stat,pvalue=pval,bonferroni_six_pvalue=min(1,6*pval),pass_05_bonferroni=pval<=.05/6,null_statistics=null,observed=observed,seconds=time.time()-t)
  output.append(o);(OUT/(key+'_null.json')).write_text(json.dumps(o,indent=2));(OUT/'null_results.json').write_text(json.dumps(output,indent=2));print('COMPLETE',key,stat,pval,flush=True)
if __name__=='__main__':main()
