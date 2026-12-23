"""X-only validation staging. No target file/column or candidate model is read.

The cached panel contains targets as its final column, but only explicitly named
RET_1..RET_20 and GROUP X columns are selected or interpreted here.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

O = Path(__file__).resolve().parent
W = O.parents[2]
CAL = W/'work/v38_calendar/calendars_corrected_2025.npz'
V39 = W/'work/v39_external'
RC = ['RET_%d' % k for k in range(1, 21)]
FN = ['scaled_RET1','scaled_factor_next','group1','group2','group3','group4']


def native_windows(day, native):
    """Union of 20 latest native sessions + next session over all four groups."""
    answer = set()
    for dates in native:
        pos = np.searchsorted(dates, np.datetime64(day), side='right')-1
        assert pos >= 19 and pos+1 < len(dates)
        answer.update(str(v) for v in dates[pos-19:pos+2])
    return answer


def group_windows(day, group, native):
    dates = native[int(group)-1]
    pos = np.searchsorted(dates, np.datetime64(day))
    assert pos >= 19 and dates[pos] == np.datetime64(day)
    return {(int(group), str(v)) for v in dates[pos-19:pos+2]}


def common_features(x, cal):
    fac = pd.read_csv(V39/'market_returns.csv')
    fac.index = fac.date.to_numpy(dtype='datetime64[D]')
    parts = []
    for group, q0 in x.groupby('GROUP'):
        q = q0.copy()
        days = cal['dates'][cal['open'][:,int(group)-1]]
        f = fac['g%d' % group].reindex(pd.Index(days)).to_numpy(float)
        pos = np.searchsorted(days,q.calendar_date.to_numpy(dtype='datetime64[D]'))
        assert np.all(days[pos] == q.calendar_date.to_numpy(dtype='datetime64[D]'))
        ids = pos[:,None]-np.arange(20)[None,:]
        r = q[RC].to_numpy(float)
        f20, fn = f[ids], f[pos+1]
        den = (f20*f20).sum(1)
        sd = r.std(1,ddof=0)
        keep = np.isfinite(r).all(1)&np.isfinite(f20).all(1)&np.isfinite(fn)&(den>0)&(sd>0)
        q['v39_eligible'] = keep
        q['scale20'] = sd
        q['scaled_RET1'] = np.clip(r[:,0]/sd,-5,5)
        q['scaled_factor_next'] = np.clip((f20*r).sum(1)/den*fn/sd,-5,5)
        q['factor_next'] = fn
        q['target_calendar_date'] = days[pos+1].astype(str)
        for k in range(1,5):q['group%d'%k] = int(group == k)
        parts.append(q)
    return pd.concat(parts,ignore_index=True).sort_values('ROW_ID').reset_index(drop=True)


def main():
    cal=np.load(CAL)
    native=[cal['dates'][cal['open'][:,g]] for g in range(4)]
    union=cal['dates'][cal['open'].any(1)]
    old=pd.read_csv(V39/'date_coverage/extended_date_map.csv')
    staged=pd.read_csv(O/'staged_date_map.csv')
    train=set().union(*(native_windows(d,native) for d in old.loc[old.role.eq('TRAIN'),'calendar_date']))
    previous=set().union(*(native_windows(d,native) for d in old.loc[~old.role.eq('TRAIN'),'calendar_date']))
    for r in staged.itertuples(index=False):
        w=native_windows(r.calendar_date,native)
        assert len(w&train)==r.train_window_overlap_count
        assert len(w&previous)==r.old_validation_window_overlap_count
        assert bool(r.eligible_strict_disjoint)==(not(w&(train|previous)))
    strict=staged.loc[staged.eligible_strict_disjoint.eq(1)].copy()
    new_windows={k:set().union(*(native_windows(d,native) for d in q.calendar_date)) for k,q in strict.groupby('segment')}
    for k,w in new_windows.items(): assert not(w&train) and not(w&previous)
    assert not (new_windows['dev_c16_s0']&new_windows['final_c17_s0'])

    # Frozen legacy rows carry predictions, not truth. Read only X/provenance/mask
    # fields plus the immutable v39 prediction. No candidate is evaluated here.
    old_records={}
    for role in ('dev','final'):
        cols=['ROW_ID','TS','GROUP','chain','calendar_date','temporal_block','primary','eligible','candidate']
        q=pd.read_csv(V39/f'validation/{role}_frozen_rows.csv.gz',usecols=cols)
        q=q.loc[q.primary&q.eligible].copy()
        q=q.rename(columns={'candidate':'v39_prediction'})
        q['population']=role
        old_records[role]=q.drop(columns=['primary','eligible'])
    dev_features=pd.read_csv(V39/'validation/dev_features.csv.gz',usecols=['GROUP','calendar_date'])
    dev_sessions=set().union(*(group_windows(d,g,native) for g,d in dev_features.drop_duplicates().itertuples(index=False,name=None)))
    c9=pd.read_csv(V39/'validation/supplementary_c9_frozen_rows.csv.gz',usecols=['ROW_ID','TS','GROUP','chain','calendar_date','temporal_block','candidate','known_outside'])
    c9['dev_window_overlap']=[bool(group_windows(r.calendar_date,r.GROUP,native)&dev_sessions) for r in c9.itertuples(index=False)]
    assert int(c9.dev_window_overlap.sum())==350
    c9.loc[c9.dev_window_overlap,['ROW_ID','TS','GROUP','calendar_date']].to_csv(O/'c9_excluded_overlap_rows.csv',index=False)
    c9=c9.loc[~c9.dev_window_overlap].copy().rename(columns={'candidate':'v39_prediction'})
    c9['population']='supplementary_c9'
    old_records['supplementary_c9_all']=c9.drop(columns=['dev_window_overlap'])
    old_records['supplementary_c9']=c9.loc[c9.known_outside].drop(columns=['dev_window_overlap','known_outside'])
    assert len(old_records['dev'])==7042 and len(old_records['final'])==8436
    assert len(c9)==21252 and len(old_records['supplementary_c9'])==8626

    need=set(strict.TS)|set(c9.TS)|set(old_records['dev'].TS)|set(old_records['final'].TS)
    panel=np.load(W/'work/panels.npz')
    names=panel['cols'].tolist()
    indices=[names.index(c) for c in RC+['GROUP']]
    assert all(i<42 for i in indices)
    did=np.flatnonzero(np.isin(panel['dates'],list(need)))
    # The last TARGET column is never selected, accessed by name, or interpreted.
    xcols=panel['A'][did][:,:,indices]
    rid=panel['rid'][did]
    di,ai=np.where(np.isfinite(rid))
    x=pd.DataFrame(xcols[di,ai,:20],columns=RC)
    x['GROUP']=xcols[di,ai,20].astype(int)
    x['ROW_ID']=rid[di,ai].astype(int)
    x['TS']=panel['dates'][did][di]
    x['allocation_index']=ai
    maps=pd.concat([old[['TS','calendar_date','chain']],strict[['TS','calendar_date','chain']]],ignore_index=True)
    assert maps.TS.is_unique
    x=x.merge(maps,on='TS',validate='many_to_one')
    x=common_features(x,cal)
    model=json.loads((V39/'target_frozen_model.json').read_text())
    coef=np.asarray(model['coefficients'],float)
    summaries={}
    for name,q in old_records.items():
        z=q.merge(x.drop(columns=['TS','GROUP','chain','calendar_date']),on='ROW_ID',validate='one_to_one')
        assert len(z)==len(q) and z.v39_eligible.all()
        if name in ('dev','final'):
            # Original float64 features remain exact. New factor inputs alone are
            # cached float32 X; parent must preserve these saved scale/features.
            prior=pd.read_csv(V39/f'validation/{name}_features.csv.gz').set_index('ROW_ID')
            for c in FN+['scale20']:
                computed=z[c].to_numpy(float)
                exact=z.ROW_ID.map(prior[c]).to_numpy(float)
                assert np.allclose(computed,exact,rtol=3e-6,atol=3e-6)
                z[c]=exact
        score=z[FN].to_numpy(float)@coef
        mismatches=int(((score>0).astype(int)!=z.v39_prediction).sum())
        assert mismatches==0,(name,mismatches)
        z.to_csv(O/f'{name}_inputs.csv.gz',index=False)
        summaries[name]=dict(rows=len(z),dates=int(z.TS.nunique()),groups={str(g):len(t) for g,t in z.groupby('GROUP')},v39_reproduction_bit_mismatches=mismatches)

    meta=np.load(W/'work/v32_validation/x_metadata.npz')
    for segment,dates in strict.groupby('segment'):
        role='dev' if int(dates.chain.iloc[0])==16 else 'final'
        z=x.loc[x.TS.isin(dates.TS)].copy()
        z['population']=segment
        u=np.searchsorted(union,z.calendar_date.to_numpy(dtype='datetime64[D]'))
        start=np.searchsorted(union,np.datetime64(staged.loc[staged.segment.eq(segment),'calendar_date'].min()))
        z['temporal_block']=(u-start)//20
        z['v39_prediction']=pd.array([None]*len(z),dtype='Int64')
        score=z.loc[z.v39_eligible,FN].to_numpy(float)@coef
        z.loc[z.v39_eligible,'v39_prediction']=(score>0).astype(int)
        bank=json.loads((W/f'work/v32_validation/{role}/all_pairs.json').read_text())
        bank={int(r['source']):r for r in bank if int(r['chain'])==int(dates.chain.iloc[0])}
        # Known successor mask is only a secondary population. c16/c17 factor
        # replication is not an original v38/v39 full-pipeline replacement test.
        source_map={int(r.TS[5:])-1:np.datetime64(r.calendar_date) for r in staged.loc[staged.segment.eq(segment)].itertuples(index=False)}
        cumulative=cal['open'].cumsum(0)
        known=[]
        for r in z.itertuples(index=False):
            i=int(r.TS[5:])-1;b=bank.get(i);yes=False
            if b and b['successor'] in source_map and meta['M'][b['successor'],r.allocation_index]:
                p=np.searchsorted(cal['dates'],source_map[i]);j=np.searchsorted(cal['dates'],source_map[b['successor']])
                yes=int(cumulative[j,r.GROUP-1]-cumulative[p,r.GROUP-1])>20
            known.append(yes)
        z['known_outside']=known
        z.to_csv(O/f'{segment}_inputs.csv.gz',index=False)
        summaries[segment]=dict(source_rows=len(z),source_dates=int(z.TS.nunique()),complete_v39_rows=int(z.v39_eligible.sum()),complete_v39_dates=int(z.loc[z.v39_eligible,'TS'].nunique()),known_outside_complete_rows=int((z.v39_eligible&z.known_outside).sum()),first_source=z.calendar_date.min(),last_source=z.calendar_date.max(),groups={str(g):dict(source_rows=len(t),complete_v39_rows=int(t.v39_eligible.sum())) for g,t in z.groupby('GROUP')})
    artifact_paths=[O/'staged_date_map.csv',O/'staging_policy.json',O/'short_policy.json',CAL,V39/'market_returns.csv',V39/'target_frozen_model.json',Path(__file__)]+list(O.glob('*_inputs.csv.gz'))+[O/'c9_excluded_overlap_rows.csv']
    audit=dict(targets_accessed=False,candidate_model_accessed=False,raw_source='work/panels.npz selected X RET_1..RET_20 and GROUP only; float32',preserved_features='Saved original float64 v39 continuous features and scale for DEV/FINAL',strict_new_periods_disjoint_from_train_and_old_validation=True,strict_new_periods_pairwise_disjoint=True,c9_overlap_rows_excluded=350,populations=summaries,hashes={str(p.relative_to(W)):hashlib.sha256(p.read_bytes()).hexdigest() for p in artifact_paths})
    (O/'inputs_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({k:v for k,v in audit.items() if k!='hashes'},indent=2))


if __name__=='__main__': main()
