"""X-only correction of active-day counts: infer per-group increments from shared windows."""
import sys,json
sys.path.insert(0,'work/v32_bayes')
from bayes_reader import *
d=load_inputs(include_dev_targets=True);O=Path('work/v32_bayes');edges=[];clocks={};confidence={}
for role in ['train','dev']:
 for ci in d['part'][role]:
  c=d['chains'][ci]
  for g in range(1,5):
   observed=[i for i in c if d['active'][i,g-1]];clock={};bad={};t=0;nbad=0
   if observed:clock[observed[0]]=0;bad[observed[0]]=0
   for i,j in zip(observed,observed[1:]):
    m=(d['G']==g)&d['M'][i]&d['M'][j];a=d['R'][i,m].astype(float);b=d['R'][j,m].astype(float);scores=[]
    for s in range(6):
     x=a[:,:20-s];y=b[:,s:];ok=np.isfinite(x)&np.isfinite(y);x=np.where(ok,x,0);y=np.where(ok,y,0);cs=(x*y).sum(1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)+1e-15);scores.append(float(np.median(cs)))
    order=np.argsort(scores);shift=int(order[-1]);score=scores[shift];margin=score-scores[order[-2]];sure=score>.95 and margin>.2;actual=shift if sure else 1;t+=actual;nbad+=int(not sure);clock[j]=t;bad[j]=nbad
    edges.append(dict(role=role,ci=ci,g=g,i=i,j=j,global_gap=c.index(j)-c.index(i),shift=shift,score=score,margin=margin,sure=sure,used_increment=actual))
   clocks[ci,g]=clock;confidence[ci,g]=bad
out=[]
for i,j,g,lag,ci in pairs(d,'dev'):
 corrected=clocks[ci,g][j]-clocks[ci,g][i];uncertain=confidence[ci,g][j]-confidence[ci,g][i];m=(d['G']==g)&d['M'][i]&d['M'][j]&np.isfinite(d['dev_y'][i]);y=d['dev_y'][i][m]>0;src=d['R'][i,m,0]>0;r=d['R'][j,m];old=r[:,lag-1]>0 if lag<=20 else src;new=r[:,corrected-1]>0 if 1<=corrected<=20 else src
 out.append(dict(i=i,j=j,g=g,ci=ci,lag=lag,corrected=corrected,uncertain=uncertain,n=int(m.sum()),old_hits=int((old==y).sum()),new_hits=int((new==y).sum()),changed=int((old!=new).sum())))
interesting=[e for e in edges if e['sure'] and e['shift']!=1]
json.dump(edges,open(O/'overlap_clock_edges.json','w'),indent=2);json.dump(out,open(O/'overlap_clock_dev.json','w'),indent=2)
print('Non-unit edges',json.dumps(interesting,indent=2));n=sum(r['n'] for r in out);print('CALENDAR DEV',n,sum(r['old_hits'] for r in out)/n,sum(r['new_hits'] for r in out)/n,'changed pairs',sum(r['lag']!=r['corrected'] for r in out),'changed bits',sum(r['changed'] for r in out),'uncertain pairs',sum(r['uncertain']>0 for r in out),flush=True)
for g in range(1,5):
 q=[r for r in out if r['g']==g];n=sum(r['n'] for r in q);print('GROUP',g,n,sum(r['old_hits'] for r in q)/n,sum(r['new_hits'] for r in q)/n,flush=True)
