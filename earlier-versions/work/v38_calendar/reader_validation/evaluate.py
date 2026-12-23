"""Fixed exact-clock reader diagnostic, no fitting or search on any targets.
Successor remains known (an oracle compared with test matching); no CSV export.
"""
import os,sys,json,pickle,csv,hashlib
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
O=Path('work/v38_calendar/reader_validation');O.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
POLICY=dict(primary='Replace readable lag1..20 with counted X-only clock and fixed v36 transport, preserve all baseline fallbacks and out-of-window predictions',secondary='Same reader, replace common-group lag>20 with source RET1; no parameter search',clock='Consecutive group observations in refined chain; maximal median per-allocation overlap cosine over shifts0..5, accepted if score>.95 and margin>.2; otherwise increment1 and flag uncertain',transport='Only lag13..19, ridge nI, TRAIN per-allocation RET1 scaling, finite blocks only',calendar_subset='Additional exact calendar dates confirmed without Y: DEV c8 and FINAL c0 segment; fixed mapping 1XTKS 2XHKG 3XKRX 4XSHG',caution=['Known successor diagnostic, not complete pipeline validation','All dates historically exposed','Uncertain clocks are not exact oracle; report separately','FINAL primary excludes components shared with TRAIN','No public score or leaderboard is used to choose rows or parameters'],seeds=[38038],parameters_frozen=True)
(O/'policy.json').write_text(json.dumps(POLICY,indent=2)+'\n')
z=np.load('/private/tmp/qrt_research/panels.npz');A=z['A'];M=np.isfinite(A[:,:,0]);G=np.nanmedian(A[:,:,41],axis=0).astype(int)
chains=[[int(d)-1 for d in c] for c in pickle.load(open('work/v25/refined.pkl','rb'))['chains']]
part=json.load(open('work/v32_validation/partitions.json'))['partitions'];tr=[d for c in part['train'] for d in chains[c]]
sd=np.nanstd(A[tr,:,0],axis=0);R=A[:,:,:20]/sd[None,:,None]
v=np.load('work/v33_fallback_validation/validation_masks.npz');comp=np.full(2522,-1,int);comp[v['source_index']]=v['component_id'];trcomps=set(comp[tr].tolist())
cal=np.load('work/v38_calendar/calendars_krx.npz');dates=cal['dates'];calopen=cal['open'];cs=calopen.cumsum(0);dmap={int(r['TS'][5:])-1:np.datetime64(r['calendar_date']) for r in csv.DictReader(open('work/v38_calendar/confirmation/confirmed_date_map.csv'))}
def calendar_lag(i,j,g):
 if i not in dmap or j not in dmap:return None
 a=int(np.searchsorted(dates,dmap[i]));b=int(np.searchsorted(dates,dmap[j]));assert dates[a]==dmap[i] and dates[b]==dmap[j] and b>a
 return int(cs[b,g-1]-cs[a,g-1])
def transport(i,j,g,L):
 m=(G==g)&M[i]&M[j];r=R[j,m,L-1].astype(float)
 if 13<=L<=19:
  U=R[i,m,:20-L].astype(float);V=R[j,m,L:].astype(float)
  if np.isfinite(U).all() and np.isfinite(V).all() and np.isfinite(r).all():r=r+(U-V)@np.linalg.solve(V.T@V+len(r)*np.eye(20-L),V.T@r)
 return m,r
roles={};edges=[]
for role in ['dev','final']:
 bank=json.load(open(f'work/v32_validation/{role}/all_pairs.json'));base=np.load('work/v36_reader/dev_inferred_transport.npz' if role=='dev' else 'work/v36_reader/replication/predictions.npz')['all_pairs'];assert base.shape==(len(bank),278)
 clocks={};uncertainty={}
 for ci in sorted(set(b['chain'] for b in bank)):
  c=chains[ci]
  for g in range(1,5):
   observed=[i for i in c if ((G==g)&M[i]).sum()>=20];clock={};bad={};t=0;nbad=0
   if observed:clock[observed[0]]=0;bad[observed[0]]=0
   for i,j in zip(observed,observed[1:]):
    m=(G==g)&M[i]&M[j];a=R[i,m].astype(float);b=R[j,m].astype(float);scores=[]
    for s in range(6):
     x=a[:,:20-s];y=b[:,s:];ok=np.isfinite(x)&np.isfinite(y);x=np.where(ok,x,0);y=np.where(ok,y,0);co=(x*y).sum(1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)+1e-15);scores.append(float(np.median(co)))
    order=np.argsort(scores);shift=int(order[-1]);score=scores[shift];margin=score-scores[order[-2]];sure=score>.95 and margin>.2;t+=shift if sure else 1;nbad+=int(not sure);clock[j]=t;bad[j]=nbad
    edges.append(dict(role=role,chain=ci,g=g,i=i,j=j,shift=shift,score=score,margin=margin,sure=sure))
   clocks[ci,g]=clock;uncertainty[ci,g]=bad
 preds={'v36':base.copy(),'clock_readable':base.copy(),'clock_ret1_outside':base.copy(),'calendar_readable':base.copy(),'calendar_ret1_outside':base.copy()};blocks=[]
 for k,row in enumerate(bank):
  i,j,ci=row['source'],row['successor'],row['chain']
  for g in range(1,5):
   m=(G==g)&M[i]&M[j]; L=None;unc=None;calL=calendar_lag(i,j,g)
   if m.sum()>=20:
    L=clocks[ci,g][j]-clocks[ci,g][i];unc=uncertainty[ci,g][j]-uncertainty[ci,g][i]
    for prefix,lag in [('clock',L),('calendar',calL)]:
     if lag is None:continue
     if 1<=lag<=20:
      _,p=transport(i,j,g,lag);finite=np.isfinite(p);ix=np.flatnonzero(m)[finite];preds[prefix+'_readable'][k,ix]=p[finite];preds[prefix+'_ret1_outside'][k,ix]=p[finite]
     elif lag>20:preds[prefix+'_ret1_outside'][k,m]=np.nan_to_num(R[i,m,0])
   blocks.append(dict(k=k,source=i,successor=j,chain=ci,component=int(comp[i]),primary=int(comp[i]) not in trcomps,group=g,dense=bool(M[i].sum()>=250),lag=L,uncertain_edges=unc,calendar_lag=calL,common=int(m.sum())))
 for name,p in preds.items():assert np.isfinite(p).all(),(role,name)
 np.savez_compressed(O/f'{role}_predictions.npz',**preds);(O/f'{role}_blocks.json').write_text(json.dumps(blocks)+'\n');roles[role]=(bank,blocks,preds)
(O/'edges.json').write_text(json.dumps(edges)+'\n')
# Freeze candidate files before touching any target arrays.
(O/'freeze.json').write_text(json.dumps(dict(hashes={str(p):sha(p) for p in [Path(__file__),O/'policy.json',O/'dev_predictions.npz',O/'final_predictions.npz',O/'dev_blocks.json',O/'final_blocks.json']},selection='No target access until all predictions are frozen'),indent=2)+'\n')
print('All predictions frozen; evaluating targets.',flush=True)
def summarize(rr,names):
 n=sum(r['n'] for r in rr);h={name:sum(r['hits'][name] for r in rr) for name in names};ch={name:sum(r['changed'][name] for r in rr) for name in names}
 return dict(n=n,blocks=len(rr),accuracy={k:val/n if n else None for k,val in h.items()},hits=h,net={k:val-h['v36'] for k,val in h.items()},changed=ch)
def boot(rr,names):
 bc={str(c):summarize([r for r in rr if r['component']==c],names) for c in sorted(set(r['component'] for r in rr))};arr=np.array([[v['n'],*[v['net'][n] for n in names]] for v in bc.values()]);rng=np.random.default_rng(38038)
 if len(arr):
  b=arr[rng.integers(len(arr),size=(20000,len(arr)))].sum(1);ci=np.quantile(b[:,1:]/b[:,:1],[.025,.975],axis=0).T
 else:ci=np.full((len(names),2),np.nan)
 return bc,{n:c.tolist() for n,c in zip(names,ci)}
allout={}
for role,(bank,blocks,preds) in roles.items():
 names=list(preds);records=[]
 for bl in blocks:
  k,i,g=bl['k'],bl['source'],bl['group'];m=M[i]&(G==g)&np.isfinite(A[i,:,42]);y=A[i,m,42]>0;b=preds['v36'][k,m]>0
  if not m.any():continue
  vals={n:preds[n][k,m]>0 for n in names};records.append(dict(**bl,n=int(m.sum()),hits={n:int((p==y).sum()) for n,p in vals.items()},changed={n:int((p!=b).sum()) for n,p in vals.items()}))
 primary=[r for r in records if r['primary']];bc,ci=boot(primary,names)
 strata={'readable':[r for r in primary if r['lag'] is not None and 1<=r['lag']<=20],'outside':[r for r in primary if r['lag'] is not None and r['lag']>20],'no_common':[r for r in primary if r['lag'] is None],'sure_readable':[r for r in primary if r['lag'] is not None and 1<=r['lag']<=20 and r['uncertain_edges']==0],'uncertain_readable':[r for r in primary if r['lag'] is not None and 1<=r['lag']<=20 and r['uncertain_edges']>0],'calendar_confirmed':[r for r in primary if r['calendar_lag'] is not None],'calendar_confirmed_readable':[r for r in primary if r['calendar_lag'] is not None and 1<=r['calendar_lag']<=20],'calendar_confirmed_outside':[r for r in primary if r['calendar_lag'] is not None and r['calendar_lag']>20]}
 out=dict(all=summarize(records,names),primary=summarize(primary,names),dense=summarize([r for r in primary if r['dense']],names),by_component=bc,component_bootstrap95=ci,strata={s:summarize(rr,names) for s,rr in strata.items()},by_group={str(g):summarize([r for r in primary if r['group']==g],names) for g in range(1,5)},by_lag={str(l):summarize([r for r in primary if r['lag']==l],names) for l in sorted(set(r['lag'] for r in primary if r['lag'] is not None))})
 allout[role]=out;(O/f'{role}_records.json').write_text(json.dumps(records)+'\n');print(role,json.dumps(out['primary']),flush=True)
(O/'metrics.json').write_text(json.dumps(allout,indent=2)+'\n')
