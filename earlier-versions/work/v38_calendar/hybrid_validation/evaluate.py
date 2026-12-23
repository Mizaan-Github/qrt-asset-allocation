"""Frozen calendar/observed-overlap hybrid, historical diagnostic only."""
import os,sys,json,csv,pickle,hashlib
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
O=Path(__file__).parent
CAL=Path('work/v38_calendar/calendars_corrected_2025.npz')
DMAP=Path('work/v38_calendar/confirmation/confirmed_date_map.csv')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
policy=dict(selection='For confirmed calendar endpoints only, retain frozen v36 inferred lag13..19 if all shared-day normalized cross-sectional correlations >0.7; otherwise native market calendar lag. No search for another empirical lag.',
 correlation_scale='Per-allocation std over all RET1..20 on X dates belonging to the validation role; mirrors X_test-only audit scaling.',
 reader_scale='Per-allocation source RET1 std on fixed TRAIN dates',
 reader='v36 fixed ridge transport for lag13..19; direct column1..20 otherwise; missing/nonfinite preserve baseline',
 primary='Hybrid readable only; preserve baseline outside20',secondary='Same, source RET1 for selected lag>20',
 uncertainty='All historical dates exposed; known successors are given; calendar coverage only two independent chains; X-clock can itself be uncertain.',
 calendar=str(CAL),calendar_sha256=sha(CAL),map=str(DMAP),map_sha256=sha(DMAP),threshold=.7,parameters_fixed_before_targets=True)
(O/'policy.json').write_text(json.dumps(policy,indent=2)+'\n')
z=np.load('/private/tmp/qrt_research/panels.npz');A=z['A'];M=np.isfinite(A[:,:,0]);G=np.nanmedian(A[:,:,41],axis=0).astype(int)
chains=[[int(d)-1 for d in c] for c in pickle.load(open('work/v25/refined.pkl','rb'))['chains']]
parts=json.load(open('work/v32_validation/partitions.json'))['partitions'];tr=[d for ci in parts['train'] for d in chains[ci]]
sd=np.nanstd(A[tr,:,0],axis=0);R=A[:,:,:20]/sd[None,:,None]
v=np.load('work/v33_fallback_validation/validation_masks.npz');comp=np.full(2522,-1,int);comp[v['source_index']]=v['component_id'];trcomps=set(comp[tr].tolist())
cal=np.load(CAL);dates=cal['dates'];cs=cal['open'].cumsum(0)
dmap={int(r['TS'][5:])-1:np.datetime64(r['calendar_date']) for r in csv.DictReader(open(DMAP))}
def calendar_lag(i,j,g):
 if i not in dmap or j not in dmap:return None
 a=int(np.searchsorted(dates,dmap[i]));b=int(np.searchsorted(dates,dmap[j]));assert dates[a]==dmap[i] and dates[b]==dmap[j] and b>a
 return int(cs[b,g-1]-cs[a,g-1])
def overlap(i,j,g,L,N):
 if L is None or not 13<=L<=19:return []
 m=(G==g)&M[i]&M[j];corr=[]
 for t in range(20-L):
  x=N[i,m,t];y=N[j,m,t+L];ok=np.isfinite(x)&np.isfinite(y);x=x[ok].astype(float);y=y[ok].astype(float)
  if len(x)<20:corr.append(None);continue
  x-=x.mean();y-=y.mean();den=np.linalg.norm(x)*np.linalg.norm(y);corr.append(float(x@y/den) if den else 0.)
 return corr
def transport(i,j,g,L):
 m=(G==g)&M[i]&M[j];r=R[j,m,L-1].astype(float)
 if 13<=L<=19:
  U=R[i,m,:20-L].astype(float);V=R[j,m,L:].astype(float)
  if np.isfinite(U).all() and np.isfinite(V).all() and np.isfinite(r).all():r=r+(U-V)@np.linalg.solve(V.T@V+len(r)*np.eye(20-L),V.T@r)
 return m,r
roles={}
for role in ['dev','final']:
 bank=json.load(open(f'work/v32_validation/{role}/all_pairs.json'))
 frozen=np.load(f'work/v38_calendar/reader_validation/{role}_predictions.npz');base=frozen['v36'];assert base.shape==(len(bank),278)
 oldblocks=json.load(open(f'work/v38_calendar/reader_validation/{role}_blocks.json'));ob={(r['k'],r['group']):r for r in oldblocks}
 if role=='dev':
  lagmap={(r['source'],r['successor'],r['group']):r['inferred_lag'] for r in json.load(open('work/v36_reader/dev_records.json'))}
 else:
  lagmap={(r['source'],r['successor'],r['group']):r['lag'] for r in json.load(open('work/v36_reader/replication/blocks.json'))}
 role_dates=[d for ci in parts[role] for d in chains[ci]]
 corr_scale=np.nanstd(A[role_dates,:,:20],axis=(0,2));N=A[:,:,:20]/(corr_scale[None,:,None]+1e-15)
 preds={'v36':base.copy(),'hybrid_readable':base.copy(),'hybrid_ret1_outside':base.copy()};blocks=[]
 for k,row in enumerate(bank):
  i,j,ci=row['source'],row['successor'],row['chain']
  for g in range(1,5):
   old=ob[k,g];m=(G==g)&M[i]&M[j];Lhat=lagmap.get((i,j,g),20 if m.sum()>=20 else None);calL=calendar_lag(i,j,g)
   cors=overlap(i,j,g,Lhat,N);strong=bool(cors and all(c is not None and c>.7 for c in cors))
   selected=None;mode='unchanged'
   if m.sum()>=20 and calL is not None:
    selected=Lhat if strong else calL;mode='empirical' if strong else 'calendar'
    if 1<=selected<=20:
     _,p=transport(i,j,g,selected);ix=np.flatnonzero(m)[np.isfinite(p)]
     preds['hybrid_readable'][k,ix]=p[np.isfinite(p)];preds['hybrid_ret1_outside'][k,ix]=p[np.isfinite(p)]
    elif selected>20:preds['hybrid_ret1_outside'][k,m]=np.nan_to_num(R[i,m,0])
   blocks.append(dict(**old,inferred_lag=Lhat,corrected_calendar_lag=calL,correlations=cors,strong=strong,selected_lag=selected,decision=mode))
 for name,p in preds.items():assert np.isfinite(p).all(),(role,name)
 np.savez_compressed(O/f'{role}_predictions.npz',**preds);(O/f'{role}_blocks.json').write_text(json.dumps(blocks)+'\n');roles[role]=(bank,blocks,preds)
(O/'freeze.json').write_text(json.dumps(dict(hashes={str(p):sha(p) for p in [Path(__file__),O/'policy.json',O/'dev_predictions.npz',O/'final_predictions.npz',O/'dev_blocks.json',O/'final_blocks.json']},selection='All predictions fixed before accessing target column'),indent=2)+'\n')
print('Predictions frozen before target evaluation.',flush=True)
def summarize(rr,names):
 n=sum(r['n'] for r in rr);h={name:sum(r['hits'][name] for r in rr) for name in names};ch={name:sum(r['changed'][name] for r in rr) for name in names}
 return dict(n=n,blocks=len(rr),accuracy={k:val/n if n else None for k,val in h.items()},hits=h,net={k:val-h['v36'] for k,val in h.items()},changed=ch)
out={}
for role,(bank,blocks,preds) in roles.items():
 names=list(preds);records=[]
 for bl in blocks:
  k,i,g=bl['k'],bl['source'],bl['group'];m=M[i]&(G==g)&np.isfinite(A[i,:,42]);y=A[i,m,42]>0;b=preds['v36'][k,m]>0
  if not m.any():continue
  vals={n:preds[n][k,m]>0 for n in names};records.append(dict(**bl,n=int(m.sum()),hits={n:int((p==y).sum()) for n,p in vals.items()},changed={n:int((p!=b).sum()) for n,p in vals.items()}))
 primary=[r for r in records if r['primary']];bc={str(c):summarize([r for r in primary if r['component']==c],names) for c in sorted(set(r['component'] for r in primary))}
 arr=np.array([[v['n'],*[v['net'][n] for n in names]] for v in bc.values()]);rng=np.random.default_rng(381238);bs=arr[rng.integers(len(arr),size=(20000,len(arr)))].sum(1);cis=np.quantile(bs[:,1:]/bs[:,:1],[.025,.975],axis=0).T
 strata={'calendar_confirmed':[r for r in primary if r['corrected_calendar_lag'] is not None], 'no_calendar':[r for r in primary if r['corrected_calendar_lag'] is None], 'selected_readable':[r for r in primary if r['selected_lag'] is not None and 1<=r['selected_lag']<=20], 'selected_outside':[r for r in primary if r['selected_lag'] is not None and r['selected_lag']>20], 'empirical':[r for r in primary if r['decision']=='empirical'],'calendar':[r for r in primary if r['decision']=='calendar'], 'no_common':[r for r in primary if r['lag'] is None]}
 eligible=[r for r in primary if r['lag'] is not None];strong=[r for r in eligible if r['strong']];outside=[r for r in eligible if r['lag']>20];strongoutside=[r for r in outside if r['strong']]
 reliability=dict(all_common_blocks=len(eligible),strong_blocks=len(strong),strong_clock_disagreements=[r for r in strong if r['inferred_lag']!=r['lag']],outside_clock_blocks=len(outside),false_strong_outside=len(strongoutside),false_strong_outside_sure=sum(r['uncertain_edges']==0 for r in strongoutside),false_strong_details=strongoutside,confirmed_selected_clock_disagreements=[r for r in primary if r['selected_lag'] is not None and r['selected_lag']!=r['lag']])
 out[role]=dict(all=summarize(records,names),primary=summarize(primary,names),dense=summarize([r for r in primary if r['dense']],names),by_component=bc,component_bootstrap95={n:c.tolist() for n,c in zip(names,cis)},strata={k:summarize(rr,names) for k,rr in strata.items()},by_group={str(g):summarize([r for r in primary if r['group']==g],names) for g in range(1,5)},reliability=reliability)
 (O/f'{role}_records.json').write_text(json.dumps(records)+'\n');print(role,json.dumps(out[role]['primary']),flush=True);print('Reliability',role,len(strong),len(reliability['strong_clock_disagreements']),len(strongoutside),len(reliability['confirmed_selected_clock_disagreements']),flush=True)
(O/'metrics.json').write_text(json.dumps(out,indent=2)+'\n')
