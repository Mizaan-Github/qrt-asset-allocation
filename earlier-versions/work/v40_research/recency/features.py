"""Reusable fixed seven-feature recency candidate; no target access."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
import numpy as np
import pandas as pd

B = Path(__file__).resolve().parent
W = B.parents[2]
FEATURE_NAMES = ['scaled_RET1', 'scaled_factor_next', 'scaled_recency_factor_next',
                 'group1', 'group2', 'group3', 'group4']
WEIGHTS = 2.0 ** (-np.arange(20, dtype=float) / 5.0)

def compute_feature_matrix(ret20, factor20, factor_next, groups,
                           reference_features=None, reference_scale=None):
    """Row-aligned input arrays ordered most recent first; returns features and eligibility.

    Missing rows have NaN features. Eligibility is based exclusively on X and public indices.
    The caller must preserve its prior prediction for every ineligible row.
    Optional reference_features is an aligned N x 6 array in v39 feature order
    [scaled_RET1, scaled_factor_next, group1, group2, group3, group4].
    Optional reference_scale is the aligned exact v39 scale20, shape (N,).
    Supply both to retain v39 features exactly and scale the new raw weighted
    factor before clipping. This matters when source returns came from float32 cache.
    """
    r, f, fn, g = (np.asarray(ret20, dtype=float), np.asarray(factor20, dtype=float),
                   np.asarray(factor_next, dtype=float), np.asarray(groups, dtype=int))
    assert r.shape == f.shape and r.ndim == 2 and r.shape[1] == 20
    assert fn.shape == g.shape == (len(r),)
    den = np.sum(f*f, axis=1)
    weighted_den = np.sum(WEIGHTS*f*f, axis=1)
    scale = np.std(r, axis=1, ddof=0)
    if reference_features is not None or reference_scale is not None:
        assert reference_features is not None and reference_scale is not None
        old = np.asarray(reference_features, dtype=float)
        scale = np.asarray(reference_scale, dtype=float)
        assert old.shape == (len(r), 6) and scale.shape == (len(r),)
    eligible = np.isfinite(r).all(1) & np.isfinite(f).all(1) & np.isfinite(fn)
    eligible &= (den > 0) & (weighted_den > 0) & (scale > 0) & np.isin(g, [1,2,3,4])
    if reference_features is not None:
        eligible &= np.isfinite(old).all(1) & np.isfinite(scale)
    z = np.full((len(r), len(FEATURE_NAMES)), np.nan)
    beta = np.full(len(r), np.nan)
    recent_beta = np.full(len(r), np.nan)
    beta[eligible] = np.sum(f[eligible]*r[eligible], axis=1) / den[eligible]
    recent_beta[eligible] = np.sum(WEIGHTS*f[eligible]*r[eligible], axis=1) / weighted_den[eligible]
    z[eligible, 0] = np.clip(r[eligible, 0]/scale[eligible], -5, 5)
    z[eligible, 1] = np.clip(beta[eligible]*fn[eligible]/scale[eligible], -5, 5)
    z[eligible, 2] = np.clip(recent_beta[eligible]*fn[eligible]/scale[eligible], -5, 5)
    z[eligible, 3:] = (g[eligible, None] == np.arange(1,5)[None, :]).astype(float)
    if reference_features is not None:
        z[eligible, :2] = old[eligible, :2]
        z[eligible, 3:] = old[eligible, 2:]
    return z, eligible, dict(scale20=scale, beta20=beta, beta_recency=recent_beta,
                             recency_factor_prediction=recent_beta*fn)

def build_train_features():
    mp = pd.read_csv(W/'work/v38_calendar/factor_date_map.csv')
    mp = mp.loc[mp.role.eq('TRAIN')].copy()
    assert sorted(mp.chain.unique()) == [1,6,7,10] and mp.TS.is_unique
    cal = np.load(W/'work/v38_calendar/calendars_corrected_2025.npz')
    union = cal['dates'][cal['open'].any(1)]
    for chain, q in mp.groupby('chain'):
        u = np.searchsorted(union, q.calendar_date.to_numpy(dtype='datetime64[D]'))
        mp.loc[q.index,'block'] = (u-u.min())//20
    mp['block'] = mp.block.astype(int)
    rc = ['RET_%d'%k for k in range(1,21)]
    raw = Path('data/X_train_9xQjqvZ.csv')
    if raw.exists():
        pieces = []
        for chunk in pd.read_csv(raw,usecols=['ROW_ID','TS','GROUP']+rc,chunksize=40000):
            pieces.append(chunk.loc[chunk.TS.isin(mp.TS)])
        x = pd.concat(pieces, ignore_index=True)
    else:
        # Cached float32 panel: select only approved TRAIN date rows and X columns.
        # No target column is indexed or interpreted.
        panel = np.load(W/'work/panels.npz')
        did = np.flatnonzero(np.isin(panel['dates'],mp.TS.to_numpy()))
        assert panel['cols'][:20].tolist() == rc
        a = panel['A'][did,:,:20]
        rid = panel['rid'][did]
        prior = pd.read_csv(W/'work/v39_external/target_train_features.csv.gz')
        assert sorted(prior.chain.unique()) == [1,6,7,10] and prior.role.eq('TRAIN').all()
        observed = np.isfinite(rid) & np.isin(rid, prior.ROW_ID.to_numpy())
        di,ai = np.where(observed)
        x = pd.DataFrame(a[di,ai,:20],columns=rc)
        x['ROW_ID'] = rid[di,ai].astype(int)
        x['GROUP'] = x.ROW_ID.map(prior.set_index('ROW_ID').GROUP).astype(int)
        x['TS'] = panel['dates'][did][di]
    x = x.merge(mp,on='TS',validate='many_to_one')
    fac = pd.read_csv(W/'work/v39_external/market_returns.csv')
    fac.index = fac.date.to_numpy(dtype='datetime64[D]')
    result, audits = [], []
    for g in range(1,5):
        q = x.loc[x.GROUP.eq(g)].copy()
        native = cal['dates'][cal['open'][:,g-1]]
        f = fac['g%d'%g].reindex(pd.Index(native)).to_numpy(dtype=float)
        pos = np.searchsorted(native,q.calendar_date.to_numpy(dtype='datetime64[D]'))
        assert np.all(native[pos] == q.calendar_date.to_numpy(dtype='datetime64[D]'))
        ids = pos[:,None]-np.arange(20)[None,:]
        inside = (ids>=0).all(1) & (pos+1<len(native))
        f20 = f[np.clip(ids,0,len(native)-1)]
        fn = f[np.minimum(pos+1,len(native)-1)]
        z, keep, detail = compute_feature_matrix(q[rc].to_numpy(dtype=float),f20,fn,q.GROUP.to_numpy())
        keep &= inside
        t = q[['ROW_ID','TS','GROUP','chain','calendar_date','block','role']].copy()
        t['eligible'] = keep
        t['target_calendar_date'] = native[np.minimum(pos+1,len(native)-1)].astype(str)
        for j,name in enumerate(FEATURE_NAMES): t[name] = z[:,j]
        for name,values in detail.items(): t[name] = values
        result.append(t)
        audits.append(dict(group=g,source_rows=len(q),eligible_rows=int(keep.sum()),
                           excluded_row_ids=q.loc[~keep,'ROW_ID'].astype(int).tolist()))
    df = pd.concat(result,ignore_index=True).sort_values('ROW_ID').reset_index(drop=True)
    assert df.ROW_ID.is_unique
    if not raw.exists():
        # Preserve all original v39 continuous/intercept features exactly, using
        # the original float64 saved feature table. Only the new weighted numerator
        # is calculated from float32 source returns; its denominator uses public
        # float64 index returns, and its scaling is the original float64 std20.
        prior = pd.read_csv(W/'work/v39_external/target_train_features.csv.gz')
        same = df.merge(prior,on='ROW_ID',suffixes=('_new','_old'),validate='one_to_one')
        assert len(same)==len(prior)
        for c in ['scaled_RET1','scaled_factor_next']:
            assert np.allclose(same[c+'_new'],same[c+'_old'],atol=3e-6,rtol=3e-6)
        p = prior.set_index('ROW_ID')
        present = df.ROW_ID.isin(p.index)
        # Reconstruct weighted unclipped prediction from beta; the home factor next
        # cancels through beta20 where nonzero, otherwise recover directly below.
        old_scale = df.ROW_ID.map(p.scale20).to_numpy()
        # The clipped old scaled feature cannot recover fn; weighted feature was
        # computed with float32 scale, so rescale its un-clipped precursor below.
        # Save proper un-clipped weighted value during group construction instead.
        df.loc[present,'scaled_recency_factor_next'] = np.clip(
            df.loc[present,'recency_factor_prediction']/old_scale[present],-5,5)
        for c in ['scaled_RET1','scaled_factor_next','scale20','beta20','group1','group2','group3','group4']:
            df.loc[present,c] = df.loc[present,'ROW_ID'].map(p[c]).to_numpy()
    return df,audits
