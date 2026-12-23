"""Pure X + public-index feature construction. No challenge targets accessed."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
import numpy as np
import pandas as pd

B = Path(__file__).resolve().parent
W = B.parent.parent
FEATURE_NAMES = ['scaled_RET1', 'scaled_factor_next', 'group1', 'group2', 'group3', 'group4']

def build_features(role='TRAIN'):
    if role not in ['TRAIN', 'dev', 'final']:
        raise ValueError('Unknown role')
    mp = pd.read_csv(W / 'work/v38_calendar/factor_date_map.csv')
    mp = mp[mp.role == role].copy()
    assert mp.TS.is_unique
    cal = np.load(W / 'work/v38_calendar/calendars_corrected_2025.npz')
    union = cal['dates'][cal['open'].any(1)]
    for chain, q in mp.groupby('chain'):
        u = np.searchsorted(union, q.calendar_date.to_numpy(dtype='datetime64[D]'))
        mp.loc[q.index, 'block'] = (u - u.min()) // 20
    mp['block'] = mp.block.astype(int)
    rc = ['RET_%d' % k for k in range(1, 21)]
    pieces = []
    for chunk in pd.read_csv('data/X_train_9xQjqvZ.csv',
                             usecols=['ROW_ID', 'TS', 'GROUP'] + rc, chunksize=40000):
        pieces.append(chunk[chunk.TS.isin(mp.TS)])
    x = pd.concat(pieces, ignore_index=True).merge(mp, on='TS', validate='many_to_one')
    assert x.role.eq(role).all()
    fac = pd.read_csv(B / 'market_returns.csv')
    fac.index = fac.date.to_numpy(dtype='datetime64[D]')
    records = []
    audit = []
    for g in range(1, 5):
        q = x[x.GROUP == g].copy()
        native = cal['dates'][cal['open'][:, g - 1]]
        f = fac['g%d' % g].reindex(pd.Index(native)).to_numpy(dtype=float)
        pos = np.searchsorted(native, q.calendar_date.to_numpy(dtype='datetime64[D]'))
        assert np.all(native[pos] == q.calendar_date.to_numpy(dtype='datetime64[D]'))
        ids = pos[:, None] - np.arange(20)[None, :]
        r = q[rc].to_numpy(dtype=float)
        inside = (ids >= 0).all(1) & (pos + 1 < len(native))
        f20 = f[np.clip(ids, 0, len(native) - 1)]
        fn = f[np.minimum(pos + 1, len(native) - 1)]
        den = np.sum(f20 ** 2, axis=1)
        scale = np.std(r, axis=1, ddof=0)
        keep = inside & np.isfinite(r).all(1) & np.isfinite(f20).all(1) & np.isfinite(fn) & (den > 0) & (scale > 0)
        beta = np.sum(f20[keep] * r[keep], axis=1) / den[keep]
        pred = beta * fn[keep]
        t = q.loc[keep, ['ROW_ID', 'TS', 'GROUP', 'chain', 'calendar_date', 'block', 'role']].copy()
        t['target_calendar_date'] = native[pos[keep] + 1].astype(str)
        t['ret1'] = r[keep, 0]
        t['scale20'] = scale[keep]
        t['beta20'] = beta
        t['factor_prediction'] = pred
        t['scaled_RET1'] = np.clip(r[keep, 0] / scale[keep], -5, 5)
        t['scaled_factor_next'] = np.clip(pred / scale[keep], -5, 5)
        for k in range(1, 5):
            t['group%d' % k] = int(g == k)
        records.append(t)
        audit.append(dict(group=g, source_rows=len(q), eligible_rows=int(keep.sum()),
                          missing_historic_factor_rows=int((~np.isfinite(f20).all(1)).sum()),
                          missing_next_factor_rows=int((~np.isfinite(fn)).sum()),
                          missing_allocation_rows=int((~np.isfinite(r).all(1)).sum()),
                          zero_scale_rows=int((scale == 0).sum())))
    result = pd.concat(records, ignore_index=True).sort_values('ROW_ID').reset_index(drop=True)
    assert result.ROW_ID.is_unique and np.isfinite(result[FEATURE_NAMES]).all().all()
    return result, audit
