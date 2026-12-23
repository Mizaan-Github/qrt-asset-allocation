"""Fixed domestic pair feature; X and public prices only, no labels."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
import pandas as pd

B=Path(__file__).resolve().parent
W=B.parents[2]
V39=W/'work/v39_external'
RET_COLUMNS=['RET_%d'%k for k in range(1,21)]
OLD_NAMES=['scaled_RET1','scaled_factor_next','group1','group2','group3','group4']
FEATURE_NAMES=['scaled_RET1','scaled_factor_next','scaled_pair_next','group1','group2','group3','group4']

def factor_tables():
    """Native dates and exactly two aligned returns, without filling any gaps."""
    cal=np.load(W/'work/v38_calendar/calendars_corrected_2025.npz')
    home=pd.read_csv(V39/'market_returns.csv')
    assert home.date.is_unique
    home.index=home.date.to_numpy(dtype='datetime64[D]')
    tables={}
    for g in range(1,5):
        days=cal['dates'][cal['open'][:,g-1]].astype('datetime64[D]')
        extra=pd.read_csv(B/'data'/('extra_g%d_native.csv'%g))
        assert extra.date.is_unique
        extra.index=extra.date.to_numpy(dtype='datetime64[D]')
        domestic=home['g%d'%g].reindex(days).to_numpy(float)
        complementary=extra['return'].reindex(days).to_numpy(float)
        tables[g]=(days,np.column_stack([domestic,complementary]))
    return tables

def add_features(x,reference_features=None,tables=None):
    """Return(features_frame,coverage_audits) for mapped X, with no label access.

    Required x columns: ROW_ID, TS, GROUP, calendar_date, RET_1..RET_20.
    All provenance columns are retained. reference_features is an optional
    ROW_ID-unique table of the exact six v39 features and scale20. Its columns
    overwrite the computed baseline exactly, and its scale normalizes the new
    raw pair prediction before clipping. Only reference rows remain eligible.
    The caller must retain original baseline predictions on ineligible rows.
    """
    assert x.ROW_ID.is_unique
    if tables is None: tables=factor_tables()
    pieces=[]
    audits=[]
    for g in range(1,5):
        q=x.loc[x.GROUP.eq(g)].copy()
        if not len(q):continue
        days,factors=tables[g]
        d=q.calendar_date.to_numpy(dtype='datetime64[D]')
        pos=np.searchsorted(days,d)
        assert np.all(pos<len(days)) and np.all(days[pos]==d)
        idx=pos[:,None]-np.arange(20)[None,:]
        within=(idx>=0).all(1)&(pos+1<len(days))
        f20=factors[np.clip(idx,0,len(days)-1)]
        fn=factors[np.minimum(pos+1,len(days)-1)]
        r=q[RET_COLUMNS].to_numpy(float)
        scale=np.std(r,axis=1,ddof=0)
        home=f20[:,:,0]
        den=np.sum(home**2,axis=1)
        rms=np.sqrt(np.mean(f20**2,axis=1))
        baseline_ok=within&np.isfinite(r).all(1)&np.isfinite(scale)&(scale>0)
        baseline_ok&=np.isfinite(home).all(1)&np.isfinite(fn[:,0])&(den>0)
        eligible=baseline_ok&np.isfinite(f20).all(axis=(1,2))&np.isfinite(fn).all(1)&(rms>1e-12).all(1)
        single=np.full(len(q),np.nan)
        single[baseline_ok]=np.sum(home[baseline_ok]*r[baseline_ok],axis=1)/den[baseline_ok]*fn[baseline_ok,0]
        pair=np.full(len(q),np.nan)
        coefficients=np.full((len(q),2),np.nan)
        z=f20[eligible]/rms[eligible,None,:]
        h=np.einsum('nki,nkj->nij',z,z)+20*np.eye(2)[None,:,:]
        b=np.einsum('nki,nk->ni',z,r[eligible])
        coef=np.linalg.solve(h,b[...,None])[...,0]
        coefficients[eligible]=coef
        pair[eligible]=np.sum(fn[eligible]/rms[eligible]*coef,axis=1)
        q['v39_eligible']=baseline_ok
        q['eligible']=eligible
        q['ret1']=r[:,0]
        q['scale20']=scale
        q['factor_prediction']=single
        q['pair_factor_prediction']=pair
        q['target_calendar_date']=days[np.minimum(pos+1,len(days)-1)].astype(str)
        q['scaled_RET1']=np.clip(r[:,0]/scale,-5,5)
        q['scaled_factor_next']=np.clip(single/scale,-5,5)
        q['scaled_pair_next']=np.clip(pair/scale,-5,5)
        for j in range(1,5):q['group%d'%j]=int(g==j)
        q['ridge_coef_home']=coefficients[:,0]
        q['ridge_coef_complement']=coefficients[:,1]
        pieces.append(q)
        audits.append(dict(group=g,rows=len(q),v39_eligible_rows=int(baseline_ok.sum()),eligible_rows=int(eligible.sum()),
                           missing_pair_history_rows=int((~np.isfinite(f20).all(axis=(1,2))).sum()),
                           missing_pair_next_rows=int((~np.isfinite(fn).all(1)).sum()),
                           nonfinite_source_rows=int((~np.isfinite(r).all(1)).sum()),
                           zero_rms_rows=int((rms<=1e-12).any(1).sum())))
    result=pd.concat(pieces,ignore_index=True).sort_values('ROW_ID').reset_index(drop=True)
    if reference_features is not None:
        ref=reference_features.copy()
        assert ref.ROW_ID.is_unique and np.isfinite(ref[OLD_NAMES+['scale20']]).all().all()
        assert set(ref.ROW_ID).issubset(set(result.ROW_ID))
        hit=result.ROW_ID.isin(ref.ROW_ID)
        aligned=ref.set_index('ROW_ID').loc[result.loc[hit,'ROW_ID']]
        result['reference_present']=hit
        for col in OLD_NAMES+['scale20']:
            result['cache_'+col]=result[col]
            result.loc[hit,col]=aligned[col].to_numpy()
        result['scaled_pair_next']=np.clip(result.pair_factor_prediction/result.scale20,-5,5)
        result['eligible']&=hit
        result['v39_eligible']=hit
        q=result.loc[hit]
        audits.append(dict(reference_overlay_rows=int(hit.sum()),
                           cache_baseline_maxabs={n:float(np.nanmax(np.abs(q['cache_'+n]-q[n]))) for n in OLD_NAMES},
                           cache_scale_max_relative_delta=float(np.nanmax(np.abs(q.cache_scale20/q.scale20-1))),
                           baseline_features_exact_after_overlay=True))
    assert np.isfinite(result.loc[result.eligible,FEATURE_NAMES].to_numpy(float)).all()
    return result,audits

def build_train_features():
    mp=pd.read_csv(W/'work/v38_calendar/factor_date_map.csv')
    mp=mp.loc[mp.role.eq('TRAIN')].copy()
    assert mp.TS.is_unique and sorted(mp.chain.unique())==[1,6,7,10]
    cal=np.load(W/'work/v38_calendar/calendars_corrected_2025.npz')
    union=cal['dates'][cal['open'].any(1)]
    for _,q in mp.groupby('chain'):
        u=np.searchsorted(union,q.calendar_date.to_numpy(dtype='datetime64[D]'))
        mp.loc[q.index,'block']=(u-u.min())//20
    mp['block']=mp.block.astype(int)
    reference=pd.read_csv(V39/'target_train_features.csv.gz')
    assert reference.role.eq('TRAIN').all() and sorted(reference.chain.unique())==[1,6,7,10]
    panel=np.load(W/'work/panels.npz')
    assert panel['cols'][:20].tolist()==RET_COLUMNS
    ii=np.flatnonzero(np.isin(panel['dates'],mp.TS.to_numpy()))
    ret=panel['A'][ii,:,:20]
    rid=panel['rid'][ii]
    found=np.isfinite(rid)&np.isin(rid,reference.ROW_ID.to_numpy())
    di,ai=np.where(found)
    x=pd.DataFrame(ret[di,ai,:],columns=RET_COLUMNS)
    x['ROW_ID']=rid[di,ai].astype(int)
    x['TS']=panel['dates'][ii][di]
    x['GROUP']=x.ROW_ID.map(reference.set_index('ROW_ID').GROUP).astype(int)
    assert len(x)==len(reference)==92776 and set(x.ROW_ID)==set(reference.ROW_ID)
    x=x.merge(mp,on='TS',validate='many_to_one')
    return add_features(x,reference_features=reference)
