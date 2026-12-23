import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np,pickle,collections,json
z=np.load('work/panels.npz');A=z['A'];dates=z['dates'];M=np.isfinite(z['rid']);c=pickle.load(open('work/chronology.pkl','rb'));pos={int(t[5:]):i for i,t in enumerate(dates)}
print('present-counts train',collections.Counter(M[:2522].sum(1)).most_common(15),flush=True)
print('test counts',collections.Counter(M[2522:].sum(1)),flush=True)
print('train distinct masks',len(np.unique(M[:2522],axis=0)),'test',len(np.unique(M[2522:],axis=0)),flush=True)
ret=[]
for aa,bb in c['succ'].items():
 i=pos[aa];j=pos[bb];m=M[i]&M[j];u=A[i,m,42];v=A[j,m,0];sg=np.mean((u>0)==(v>0))
 x=A[i,m,:19];y=A[j,m,1:20];sim=np.sum(x*y,axis=1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)+1e-20)
 ret.append([int(aa),int(bb),sg,float(np.median(sim)),int(np.sum(sim>.995)),int(m.sum())])
print('rejected',sorted([x for x in ret if x[0] not in c['good']],key=lambda x:x[2]),flush=True)
json.dump(ret,open('work/v25/links.json','w'))
# Date/allocation-level signs, distributions and correlation structure.
print('groups',np.unique(A[:,:,41][np.isfinite(A[:,:,41])]),flush=True)
