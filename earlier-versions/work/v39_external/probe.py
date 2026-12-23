"""Fixed domestic-factor pseudo-target experiment: TRAIN X only, no Y access."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

B = Path(__file__).resolve().parent
W = B.parent.parent
POLICY = B / 'probe_policy.json'

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def corr(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])

def summary(d):
    if not len(d):
        return {'rows': 0}
    bydate = d.groupby('calendar_date')
    c = [corr(q.pseudo_target, q.prediction) for _, q in bydate]
    c = [v for v in c if v is not None]
    return dict(rows=len(d), dates=d.calendar_date.nunique(),
                accuracy=float(d.correct.mean()),
                correlation=corr(d.pseudo_target, d.prediction),
                equal_date_accuracy=float(bydate.correct.mean().mean()),
                mean_cross_sectional_correlation=float(np.mean(c)) if c else None,
                zero_predictions=int((d.prediction == 0).sum()),
                positive_prediction_fraction=float((d.prediction > 0).mean()),
                positive_pseudo_target_fraction=float((d.pseudo_target > 0).mean()))

def bootstrap(d):
    """Resample independent-looking blocks, not individual correlated rows."""
    if not len(d):
        return None
    groups = []
    for chain, q in d.groupby('chain'):
        z = q.groupby('block').correct.agg(['sum', 'count']).to_numpy(dtype=float)
        groups.append(z)
    rng = np.random.default_rng(39001)
    dist = []
    for _ in range(2000):
        samples = [z[rng.integers(len(z), size=len(z))].sum(axis=0) for z in groups]
        total = np.sum(samples, axis=0)
        dist.append(total[0] / total[1])
    return dict(blocks=sum(len(z) for z in groups), chains=len(groups),
                interval95=np.quantile(dist, [.025, .975]).tolist(),
                method='20 union-session blocks; bootstrap stratified within chain',
                limitation='Only four TRAIN chains; adjacent blocks can remain dependent.')

def main():
    policy = json.loads(POLICY.read_text())
    mp = pd.read_csv(W / 'work/v38_calendar/factor_date_map.csv')
    mp = mp[mp.role == 'TRAIN'].copy()
    assert len(mp) == 368 and sorted(mp.chain.unique()) == [1, 6, 7, 10]
    assert mp.TS.is_unique and mp.calendar_date.is_unique
    C = np.load(W / policy['calendar'])
    assert C['names'].tolist() == ['XTKS', 'XHKG', 'XKRX', 'XSHG']
    union = C['dates'][C['open'].any(axis=1)]
    for chain, q in mp.groupby('chain'):
        u = np.searchsorted(union, q.calendar_date.to_numpy(dtype='datetime64[D]'))
        mp.loc[q.index, 'block'] = (u - u.min()) // 20
    mp['block'] = mp.block.astype(int)
    # Select only TRAIN TS while reading X. No target CSV or saved target/prediction cache.
    rc = ['RET_%d' % k for k in range(1, 21)]
    pieces = []
    for chunk in pd.read_csv('data/X_train_9xQjqvZ.csv',
                             usecols=['ROW_ID', 'TS', 'GROUP'] + rc, chunksize=40000):
        pieces.append(chunk[chunk.TS.isin(mp.TS)])
    x = pd.concat(pieces, ignore_index=True).merge(mp, on='TS', validate='many_to_one')
    assert x.role.eq('TRAIN').all()
    market_path = B / 'market_returns.csv'
    fac = pd.read_csv(market_path)
    assert fac.date.is_unique and all(c in fac for c in ['g1', 'g2', 'g3', 'g4'])
    fac.index = fac.date.to_numpy(dtype='datetime64[D]')
    audit = dict(target_data_read=False, roles=['TRAIN'], source_rows=len(x),
                 source_dates=x.TS.nunique(), date_map_sha256=digest(W / 'work/v38_calendar/factor_date_map.csv'),
                 calendar_sha256=digest(W / policy['calendar']),
                 factor_sha256=digest(market_path), policy_sha256=digest(POLICY),
                 script_sha256=digest(__file__), coverage=[], anomalies=[])
    pieces = []
    for g in range(1, 5):
        q = x[x.GROUP == g].copy()
        native = C['dates'][C['open'][:, g - 1]]
        f = fac['g%d' % g].reindex(pd.Index(native)).to_numpy(dtype=float)
        pos = np.searchsorted(native, q.calendar_date.to_numpy(dtype='datetime64[D]'))
        validdate = (pos < len(native)) & (native[np.minimum(pos, len(native) - 1)] == q.calendar_date.to_numpy(dtype='datetime64[D]'))
        if not validdate.all():
            audit['anomalies'].append(dict(group=g, kind='source_on_closed_native_day', dates=q.loc[~validdate, 'calendar_date'].unique().tolist(), rows=int((~validdate).sum())))
        r = q[rc].to_numpy(dtype=float)
        for shift in [0, -1, 1]:
            indices = pos[:, None] + shift - np.arange(20)[None, :]
            inbounds = ((indices >= 0) & (indices < len(native))).all(axis=1)
            fs = f[np.clip(indices, 0, len(native) - 1)]
            completefactor = np.isfinite(fs).all(axis=1)
            completer = np.isfinite(r).all(axis=1)
            den = np.sum(fs[:, 1:] ** 2, axis=1)
            keep = validdate & inbounds & completefactor & completer & (den > 0)
            a = r[keep, 1:]; h = fs[keep, 1:]
            beta = np.sum(a * h, axis=1) / den[keep]
            p = beta * fs[keep, 0]
            ac = a - a.mean(axis=1, keepdims=True)
            hc = h - h.mean(axis=1, keepdims=True)
            with np.errstate(divide='ignore', invalid='ignore'):
                historical_corr = np.sum(ac * hc, axis=1) / np.sqrt(np.sum(ac ** 2, axis=1) * np.sum(hc ** 2, axis=1))
            t = q.loc[keep, ['ROW_ID', 'TS', 'GROUP', 'chain', 'calendar_date', 'block']].copy()
            t['shift'] = shift
            t['pseudo_target'] = r[keep, 0]
            t['prediction'] = p
            t['hist_corr'] = historical_corr
            t['beta'] = beta
            t['correct'] = (p > 0) == (r[keep, 0] > 0)
            pieces.append(t)
            missing_dates = native[np.unique(np.clip(indices[validdate & inbounds & ~completefactor], 0, len(native) - 1))]
            missing_dates = [str(d) for d in missing_dates if not np.isfinite(f[np.searchsorted(native, d)])]
            audit['coverage'].append(dict(group=g, shift=shift, source_rows=len(q), eligible_rows=int(keep.sum()), missing_factor_rows=int((~completefactor).sum()), missing_return_rows=int((~completer).sum()), factor_missing_native_dates=missing_dates))
    p = pd.concat(pieces, ignore_index=True)
    p.to_csv(B / 'train_pseudo_predictions.csv.gz', index=False)
    results = []
    for shift in [0, -1, 1]:
        for threshold in [0, .3, .5]:
            keep = p['shift'] == shift
            if threshold > 0:
                keep &= p.hist_corr.abs() >= threshold
            q = p[keep]
            result = dict(shift=shift, diagnostic_historical_corr_threshold=threshold,
                          all=summary(q), bootstrap_accuracy=bootstrap(q),
                          by_group={str(g): summary(a) for g, a in q.groupby('GROUP')},
                          by_chain={str(g): summary(a) for g, a in q.groupby('chain')},
                          by_chain_group={str(c) + ':' + str(g): summary(a) for (c, g), a in q.groupby(['chain', 'GROUP'])})
            results.append(result)
    (B / 'probe_audit.json').write_text(json.dumps(audit, indent=2))
    (B / 'probe_results.json').write_text(json.dumps(results, indent=2))
    for result in results:
        print(json.dumps({k: result[k] for k in ['shift', 'diagnostic_historical_corr_threshold', 'all', 'bootstrap_accuracy']}), flush=True)

if __name__ == '__main__':
    main()
