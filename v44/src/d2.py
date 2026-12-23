"""D2 : regression à noyau « temps x actions » (label-free).
Pour un bloc (snapshot source p, groupe g) et chaque allocation a :
  observations = RET_1..RET_20 de a dans les snapshots p-K..p+K (K voisins de chaque côté)
  noyau(i,j)   = rho^{|snapshot_i - snapshot_j|} * <x_{jour_i}, x_{jour_j}>   (x = rendements des titres de l'univers)
  cible        = jour natif suivant la date source ; prédiction = k*' (K+lam I)^-1 y, lam = LAM*trace(K)/n
"""
import numpy as np, pandas as pd
import common as C
RHO, LAM, KN = 0.92, 0.1, 6

class Panel:
    def __init__(self, dates, ret, member_fn):
        self.dates = dates.astype('datetime64[D]'); self.ret = ret; self.member_fn = member_fn
    def idx(self, d): return np.searchsorted(self.dates, np.datetime64(d, 'D'))

def day_vectors(P, days, universe_cols):
    """matrice (len(days), len(universe)) ; jours absents du panneau ou rendements manquants -> 0"""
    out = np.zeros((len(days), len(universe_cols)), np.float64)
    ii = np.searchsorted(P.dates, days)
    ok = (ii < len(P.dates)); ok[ok] &= (P.dates[ii[ok]] == days[ok])
    r = P.ret[ii[ok]][:, universe_cols].astype(np.float64)
    r[~np.isfinite(r)] = 0.0
    out[ok] = r
    return out

def d2_block(x, mp, g, p, P, native, extra=None, kn=KN, rho=RHO, lam=LAM, rows=None, shift=False, drop=None):
    """drop=k : contrôle sans cible, on prédit RET_k de la source après avoir retiré ce jour de TOUTES les fenêtres.
    x: X_test (fusionné aux dates), mp: carte des dates, p: position du snapshot source.
    extra(days)->(len(days),m) colonnes supplémentaires (flux) ; rows: sous-ensemble de ROW_ID à prédire."""
    ts = mp.TS.values; dates = pd.to_datetime(mp.calendar_date).values.astype('datetime64[D]')
    xs = x[(x.GROUP == g)]
    src = xs[xs.TS == ts[p]]
    if rows is not None: src = src[src.ROW_ID.isin(rows)]
    if len(src) == 0: return pd.Series(dtype=float)
    if shift:   # fenêtre de 2*kn+1 snapshots, décalée aux bords de la série
        lo = min(max(0, p-kn), max(0, len(ts)-(2*kn+1))); snaps = list(range(lo, min(len(ts), lo+2*kn+1)))
    else:
        snaps = [q for q in range(max(0, p-kn), min(len(ts), p+kn+1))]
    # jours natifs de chaque fenêtre : RET_k <-> séance pos_q-(k-1)
    days_of, pos_of = {}, {}
    for q in snaps:
        pq = np.searchsorted(native, dates[q], side='right') - 1     # dernière séance <= date du snapshot
        pos_of[q] = pq
        days_of[q] = native[pq - np.arange(20)]                      # RET_1..RET_20
    pt = pos_of[p] + 1 if drop is None else pos_of[p] - (drop - 1)
    tday = native[pt]
    # univers
    cols = P.member_fn(dates[p])
    alldays = np.concatenate([days_of[q] for q in snaps] + [np.array([tday])])
    X = day_vectors(P, alldays, cols)
    if extra is not None: X = np.hstack([X, extra(alldays)])
    G = X @ X.T
    nobs = 20 * len(snaps)
    usable = np.ones(nobs, bool) if drop is None else (alldays[:nobs] != tday)
    sid = np.repeat(np.array(snaps), 20)
    D = rho ** np.abs(sid[:, None] - sid[None, :])
    Kall = G[:nobs, :nobs] * D
    kstar_all = G[nobs, :nobs] * (rho ** np.abs(p - sid))
    bysnap = {}
    for q in snaps:
        b = xs[xs.TS == ts[q]]; bysnap[q] = dict(zip(b.ALLOCATION, b[C.RC].to_numpy(float)))
    res = {}
    for r in src.itertuples():
        keep = []; yv = []
        for si, q in enumerate(snaps):
            b = bysnap[q]
            if r.ALLOCATION in b:
                v = b[r.ALLOCATION]
                keep.append(np.arange(si*20, si*20+20)); yv.append(v)
        keep = np.concatenate(keep); y = np.concatenate(yv)
        fin = np.isfinite(y) & usable[keep]; keep = keep[fin]; y = y[fin]
        K = Kall[np.ix_(keep, keep)]
        lamb = lam * np.trace(K) / len(keep)
        a = np.linalg.solve(K + lamb * np.eye(len(keep)), y)
        res[r.ROW_ID] = float(kstar_all[keep] @ a)
    return pd.Series(res)
