"""Four-market factors from X and public closes only; no labels are accessed."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
import numpy as np
import pandas as pd

B = Path(__file__).resolve().parent
W = B.parents[2]
V39 = W / 'work/v39_external'
RET_COLUMNS = ['RET_%d' % k for k in range(1, 21)]
FEATURE_NAMES = ['scaled_RET1', 'scaled_factor_next', 'scaled_multi_next',
                 'group1', 'group2', 'group3', 'group4']


def factor_intervals(calendar=None):
    """Return native source dates and correctly aligned four-factor returns.

    Missing public prices on expected native sessions are not forward-filled.
    Calendar-closed sessions use the last native close; this is an actual zero
    cumulative foreign-index change if that market remained closed throughout.
    """
    if calendar is None:
        calendar = np.load(W / 'work/v38_calendar/calendars_corrected_2025.npz')
    dates = calendar['dates'].astype('datetime64[D]')
    native = [dates[calendar['open'][:, j]] for j in range(4)]
    prices = []
    missing_prefix = []
    for j in range(4):
        f = pd.read_csv(V39 / ('index_g%d_native.csv' % (j + 1)))
        s = pd.Series(f.close.to_numpy(float), index=f.date.to_numpy(dtype='datetime64[D]'))
        c = s.reindex(native[j]).to_numpy(float)
        prices.append(c)
        missing_prefix.append(np.r_[0, np.cumsum(~np.isfinite(c))])
    tables = {}
    for source_group in range(4):
        days = native[source_group]
        values = np.full((len(days), 4), np.nan)
        for j in range(4):
            last = np.searchsorted(native[j], days, side='right') - 1
            lo, hi = last[:-1], last[1:]
            valid = (lo >= 0) & (hi >= 0)
            lo_safe = np.maximum(lo, 0)
            hi_safe = np.maximum(hi, 0)
            a, b = prices[j][lo_safe], prices[j][hi_safe]
            # Inclusive interval includes prior endpoint to reject missing close.
            missing = missing_prefix[j][hi_safe + 1] - missing_prefix[j][lo_safe]
            valid &= (missing == 0) & np.isfinite(a) & np.isfinite(b) & (a != 0)
            values[1:, j] = np.where(valid, b / a - 1.0, np.nan)
        tables[source_group + 1] = (days, values)
    return tables


def add_features(x, tables=None, reference_features=None):
    """Accept mapped X rows; return all rows with eligibility and seven features.

    Mandatory columns: ROW_ID, TS, GROUP, calendar_date, RET_1..RET_20.
    Extra provenance columns are retained, making this reusable for validation
    or test application under a separately approved policy. If supplied,
    reference_features must contain the frozen v39 six features and scale20.
    Only its ROW_IDs are eligible, its six features are copied exactly, and its
    exact scale20 normalizes the new factor BEFORE clipping. This keeps the
    float32 panel cache from perturbing the existing v39 signal.
    """
    assert x.ROW_ID.is_unique
    if tables is None:
        tables = factor_intervals()
    pieces = []
    audits = []
    for g in range(1, 5):
        q = x.loc[x.GROUP.eq(g)].copy()
        if not len(q):
            continue
        days, factors = tables[g]
        d = q.calendar_date.to_numpy(dtype='datetime64[D]')
        pos = np.searchsorted(days, d)
        assert np.all(pos < len(days)) and np.all(days[pos] == d)
        idx = pos[:, None] - np.arange(20)[None, :]
        within = (idx >= 0).all(1) & (pos + 1 < len(days))
        f20 = factors[np.clip(idx, 0, len(days) - 1)]
        fn = factors[np.minimum(pos + 1, len(days) - 1)]
        r = q[RET_COLUMNS].to_numpy(float)
        scale = np.std(r, axis=1, ddof=0)
        rms = np.sqrt(np.mean(f20 ** 2, axis=1))
        domestic = f20[:, :, g - 1]
        den = np.sum(domestic ** 2, axis=1)
        reference_ok = within & np.isfinite(r).all(1) & (scale > 0) & np.isfinite(scale)
        reference_ok &= np.isfinite(domestic).all(1) & np.isfinite(fn[:, g - 1]) & (den > 0)
        eligible = reference_ok & np.isfinite(f20).all(axis=(1, 2)) & np.isfinite(fn).all(1)
        eligible &= (rms > 1e-12).all(1)
        single = np.full(len(q), np.nan)
        single[reference_ok] = (np.sum(domestic[reference_ok] * r[reference_ok], axis=1) /
                                den[reference_ok]) * fn[reference_ok, g - 1]
        multi = np.full(len(q), np.nan)
        coefficients = np.full((len(q), 4), np.nan)
        z = f20[eligible] / rms[eligible, None, :]
        h = np.einsum('nki,nkj->nij', z, z) + 20.0 * np.eye(4)[None, :, :]
        b = np.einsum('nki,nk->ni', z, r[eligible])
        coef = np.linalg.solve(h, b[..., None])[..., 0]
        coefficients[eligible] = coef
        multi[eligible] = np.sum((fn[eligible] / rms[eligible]) * coef, axis=1)
        q['v39_eligible'] = reference_ok
        q['eligible'] = eligible
        q['ret1'] = r[:, 0]
        q['scale20'] = scale
        q['factor_prediction'] = single
        q['multifactor_prediction'] = multi
        q['target_calendar_date'] = days[np.minimum(pos + 1, len(days) - 1)].astype(str)
        q['scaled_RET1'] = np.clip(r[:, 0] / scale, -5, 5)
        q['scaled_factor_next'] = np.clip(single / scale, -5, 5)
        q['scaled_multi_next'] = np.clip(multi / scale, -5, 5)
        for j in range(4):
            q['group%d' % (j + 1)] = int(g == j + 1)
            q['ridge_coef%d' % (j + 1)] = coefficients[:, j]
        pieces.append(q)
        audits.append(dict(group=g, source_rows=len(q), v39_eligible_rows=int(reference_ok.sum()),
                           eligible_rows=int(eligible.sum()),
                           missing_historic_factor_rows=int((~np.isfinite(f20).all(axis=(1, 2))).sum()),
                           missing_next_factor_rows=int((~np.isfinite(fn).all(1)).sum()),
                           nonfinite_allocation_rows=int((~np.isfinite(r).all(1)).sum()),
                           zero_factor_rms_rows=int((rms <= 1e-12).any(1).sum())))
    result = pd.concat(pieces, ignore_index=True).sort_values('ROW_ID').reset_index(drop=True)
    if reference_features is not None:
        ref = reference_features.copy()
        baseline_names = ['scaled_RET1', 'scaled_factor_next',
                          'group1', 'group2', 'group3', 'group4']
        assert ref.ROW_ID.is_unique and np.isfinite(ref[baseline_names + ['scale20']]).all().all()
        assert set(ref.ROW_ID).issubset(set(result.ROW_ID))
        result['reference_present'] = result.ROW_ID.isin(ref.ROW_ID)
        indexed = ref.set_index('ROW_ID')
        hit = result.reference_present
        aligned = indexed.loc[result.loc[hit, 'ROW_ID']]
        for column in baseline_names + ['scale20']:
            result['cache_' + column] = result[column]
            result.loc[hit, column] = aligned[column].to_numpy()
        result['scaled_multi_next'] = np.clip(
            result.multifactor_prediction / result.scale20, -5, 5)
        result['eligible'] &= result.reference_present
        result['v39_eligible'] = result.reference_present
        cache = result.loc[hit]
        audits.append(dict(reference_overlay_rows=int(hit.sum()),
                           cache_baseline_maxabs={n: float(np.nanmax(np.abs(
                               cache['cache_' + n] - cache[n]))) for n in baseline_names},
                           cache_scale_max_relative_delta=float(np.nanmax(np.abs(
                               cache.cache_scale20 / cache.scale20 - 1))),
                           exact_reference_features_after_overlay=True))
    assert np.isfinite(result.loc[result.eligible, FEATURE_NAMES].to_numpy(float)).all()
    return result, audits


def build_role(role='TRAIN'):
    if role != 'TRAIN':
        raise ValueError('This research runner is restricted to TRAIN; call add_features for authorized validation')
    mp = pd.read_csv(W / 'work/v38_calendar/factor_date_map.csv')
    mp = mp[mp.role.eq(role)].copy()
    assert mp.TS.is_unique
    cal = np.load(W / 'work/v38_calendar/calendars_corrected_2025.npz')
    union = cal['dates'][cal['open'].any(1)]
    for chain, q in mp.groupby('chain'):
        u = np.searchsorted(union, q.calendar_date.to_numpy(dtype='datetime64[D]'))
        mp.loc[q.index, 'block'] = (u - u.min()) // 20
    mp['block'] = mp.block.astype(int)
    assert sorted(mp.chain.unique()) == [1, 6, 7, 10]
    # Only RET_1..20 on the admitted TRAIN dates are extracted. The target
    # column in the shared archive is never indexed or inspected.
    meta = np.load(W / 'work/v32_validation/x_metadata.npz')
    panel = np.load(W / 'work/panels.npz')
    assert panel['cols'][:20].tolist() == RET_COLUMNS
    source_indices = mp.TS.str.extract(r'(\d+)$')[0].astype(int).to_numpy() - 1
    dates = panel['dates'][source_indices]
    assert np.array_equal(dates, mp.TS.to_numpy())
    ret = panel['A'][source_indices, :, :20]
    row_id = meta['rid'][source_indices]
    valid = meta['M'][source_indices]
    ii, aa = np.nonzero(valid)
    x = pd.DataFrame(ret[ii, aa].astype(float), columns=RET_COLUMNS)
    x['ROW_ID'] = row_id[ii, aa]
    x['TS'] = dates[ii]
    x['GROUP'] = meta['G'][aa]
    assert np.all(x.ROW_ID >= 0)
    x = x.merge(mp, on='TS', validate='many_to_one')
    assert x.role.eq(role).all()
    reference = pd.read_csv(V39 / 'target_train_features.csv.gz')
    assert reference.role.eq('TRAIN').all() and sorted(reference.chain.unique()) == [1, 6, 7, 10]
    return add_features(x, reference_features=reference)
