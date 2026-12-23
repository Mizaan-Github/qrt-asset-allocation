"""Shared validation I/O. Models and candidate selection are kept outside."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import csv,json,hashlib
import numpy as np
import pandas as pd
B=Path(__file__).resolve().parent;W=B.parents[1];V39=W/'work/v39_external'
RET=[f'RET_{k}' for k in range(1,21)]
OLD_FEATURES=['scaled_RET1','scaled_factor_next','group1','group2','group3','group4']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_json(p):return json.loads(Path(p).read_text())
def save_json(p,q):Path(p).write_text(json.dumps(q,indent=2)+'\n')

def cached_x(date_map):
    """Only mapped X rows and the first20returns+GROUP are interpreted."""
    assert date_map.TS.is_unique
    z=np.load(W/'work/panels.npz');names=z['cols'].tolist()
    ci=[names.index(c) for c in RET+['GROUP']]
    assert max(ci)<names.index('TARGET') if 'TARGET' in names else max(ci)<42
    di=np.flatnonzero(np.isin(z['dates'],date_map.TS.to_numpy()))
    a=z['A'][di][:,:,ci];rid=z['rid'][di]
    ti,ai=np.where(np.isfinite(rid)&(rid>=0))
    q=pd.DataFrame(a[ti,ai,:20],columns=RET)
    q['ROW_ID']=rid[ti,ai].astype(np.int64);q['GROUP']=a[ti,ai,20].astype(int)
    q['TS']=z['dates'][di][ti];q['ALLOCATION']=z['alloc'][ai]
    q=q.merge(date_map,on='TS',validate='many_to_one')
    assert q.ROW_ID.is_unique and len(q.TS.unique())==len(date_map)
    return q

def domestic_features(x):
    """v39 features for additional X-only dates with no original exact feature table."""
    cal=np.load(W/'work/v38_calendar/calendars_corrected_2025.npz')
    fac=pd.read_csv(V39/'market_returns.csv');fac.index=fac.date.to_numpy(dtype='datetime64[D]')
    pieces=[]
    for g in range(1,5):
        q=x[x.GROUP==g].copy();native=cal['dates'][cal['open'][:,g-1]]
        f=fac[f'g{g}'].reindex(pd.Index(native)).to_numpy(float)
        pos=np.searchsorted(native,q.calendar_date.to_numpy(dtype='datetime64[D]'))
        assert np.array_equal(native[pos],q.calendar_date.to_numpy(dtype='datetime64[D]'))
        h=pos[:,None]-np.arange(20)[None,:];assert (h>=0).all() and (pos+1<len(native)).all()
        r=q[RET].to_numpy(float);f20=f[h];fn=f[pos+1]
        sd=np.std(r,axis=1);den=np.sum(f20*f20,axis=1)
        ok=np.isfinite(r).all(1)&np.isfinite(f20).all(1)&np.isfinite(fn)&(sd>0)&(den>0)
        q=q.loc[ok,['ROW_ID','TS','GROUP','calendar_date']].copy()
        beta=np.sum(r[ok]*f20[ok],axis=1)/den[ok]
        q['scale20']=sd[ok];q['scaled_RET1']=np.clip(r[ok,0]/sd[ok],-5,5)
        q['scaled_factor_next']=np.clip(beta*fn[ok]/sd[ok],-5,5)
        q['target_calendar_date']=native[pos[ok]+1].astype(str)
        for k in range(1,5):q[f'group{k}']=int(g==k)
        pieces.append(q)
    return pd.concat(pieces,ignore_index=True)

def historical_rows(role):
    """Frozen v39 decision rows. No Y file accessed in preparation."""
    if role in ['dev','final']:
        rows=pd.read_csv(V39/f'validation/{role}_frozen_rows.csv.gz')
        rows=rows[rows.primary].copy()
        features=pd.read_csv(V39/f'validation/{role}_features.csv.gz')
        rows['v39_prediction']=rows.candidate.astype(int)
        rows['allowed']=rows.eligible.astype(bool)
        rows['period']=role
        mp=pd.read_csv(W/'work/v38_calendar/factor_date_map.csv')
        mp=mp[mp.role==role].copy()
    elif role=='supplementary':
        rows=pd.read_csv(V39/'validation/supplementary_c9_frozen_rows.csv.gz')
        rows['v39_prediction']=rows.candidate.astype(int)
        rows['allowed']=rows.known_outside.astype(bool)
        rows['period']='supplementary'
        mp=pd.read_csv(V39/'date_coverage/additional_date_map.csv')
        features=None
        # Remove the350supplementary rows sharing any historic/target market
        # session with the original DEV feature set. This rule is fixed X-only.
        cal=np.load(W/'work/v38_calendar/calendars_corrected_2025.npz')
        dev=pd.read_csv(V39/'validation/dev_features.csv.gz')
        safe=np.ones(len(rows),bool)
        for g in range(1,5):
            native=cal['dates'][cal['open'][:,g-1]]
            old=np.searchsorted(native,dev.loc[dev.GROUP==g,'calendar_date'].unique().astype('datetime64[D]'))
            used=set((old[:,None]+np.arange(-19,2)[None,:]).ravel().tolist())
            mask=rows.GROUP.to_numpy()==g
            pos=np.searchsorted(native,rows.loc[mask,'calendar_date'].to_numpy(dtype='datetime64[D]'))
            safe[mask]=[not bool(set(range(int(p)-19,int(p)+2))&used) for p in pos]
        assert int((~safe).sum())==350
        rows=rows.loc[safe].copy()
    else:raise ValueError(role)
    x=cached_x(mp)
    if features is None:features=domestic_features(x)
    return rows,x,features

def binary_metrics(q):
    if not len(q):return dict(rows=0,dates=0,changes=0,net=0,gain=None)
    y=q.truth.to_numpy(bool);b=q.v39_prediction.to_numpy(int)==y;p=q.v40_prediction.to_numpy(int)==y
    return dict(rows=len(q),dates=int(q.TS.nunique()),changes=int((q.v39_prediction!=q.v40_prediction).sum()),
                wins=int((p&~b).sum()),losses=int((~p&b).sum()),net=int(p.sum()-b.sum()),
                v39_accuracy=float(b.mean()),v40_accuracy=float(p.mean()),gain=float(p.mean()-b.mean()))

def bootstrap(q,seed=40040,draws=10000,level=.95):
    q=q.copy();q['gain']=(q.v40_prediction==q.truth).astype(int)-(q.v39_prediction==q.truth).astype(int)
    strata=[r.groupby('temporal_block').agg(gain=('gain','sum'),n=('ROW_ID','size')).to_numpy(float) for _,r in q.groupby('period')]
    rng=np.random.default_rng(seed);dist=[]
    for _ in range(draws):
        s=sum((a[rng.integers(len(a),size=len(a))].sum(0) for a in strata),start=np.zeros(2))
        dist.append(s[0]/s[1])
    return dict(level=level,interval=np.quantile(dist,[(1-level)/2,1-(1-level)/2]).tolist(),
      periods=len(strata),blocks=sum(map(len,strata)),draws=draws,seed=seed)

def previously_admitted_labels(ids):
    wanted=set(map(int,ids));out={}
    with open('data/y_train_Ppwhaz8.csv',newline='') as f:
        r=csv.reader(f);assert next(r)==['ROW_ID','target']
        for a,b in r:
            k=int(a)
            if k in wanted:out[k]=float(b)>0
    assert set(out)==wanted
    return out
