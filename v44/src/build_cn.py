"""Construit le panneau chinois (CSI 300 daté) depuis qlib_bin (chenditc/investment_data).
Sortie : cache/panel_g4.npz avec dates, ret (T,N), member (T,N), codes.
Usage : python3 build_cn.py CHEMIN_QLIB_BIN CHEMIN_CACHE
"""
import sys, numpy as np, pandas as pd, os
q, out = sys.argv[1], sys.argv[2]
cal = pd.to_datetime(open(f'{q}/calendars/day.txt').read().split()).values.astype('datetime64[D]')
inst = pd.read_csv(f'{q}/instruments/csi300.txt', sep='\t', header=None, names=['code','start','end'], parse_dates=['start','end'])
codes = sorted(inst.code.unique())
i0 = np.searchsorted(cal, np.datetime64('2007-06-01'))      # un peu de marge avant 2008
cal2 = cal[i0:]; T = len(cal2)
def read(code, name):
    p = f'{q}/features/{code.lower()}/{name}.day.bin'
    if not os.path.exists(p): return None
    a = np.fromfile(p, dtype='<f4'); s = int(a[0]); v = a[1:]
    full = np.full(len(cal), np.nan, np.float32); full[s:s+len(v)] = v[:len(cal)-s]
    return full[i0:]
adj = np.full((T, len(codes)), np.nan, np.float32); chg = adj.copy()
for j, c in enumerate(codes):
    a = read(c, 'adjclose'); b = read(c, 'change')
    if a is not None: adj[:, j] = a
    if b is not None: chg[:, j] = b
ret = np.full_like(adj, np.nan); ret[1:] = adj[1:] / adj[:-1] - 1
member = np.zeros((T, len(codes)), bool)
cidx = {c: j for j, c in enumerate(codes)}
for r in inst.itertuples():
    a = np.searchsorted(cal2, np.datetime64(r.start.date())); b = np.searchsorted(cal2, np.datetime64(r.end.date()), side='right')
    member[a:b, cidx[r.code]] = True
np.savez_compressed(f'{out}/panel_g4.npz', dates=cal2, ret=ret, change=chg, member=member, codes=np.array(codes))
ok = np.isfinite(ret) & np.isfinite(chg)
print('T', T, 'N', len(codes), 'corr(ret,change)=%.5f' % np.corrcoef(ret[ok][:200000], chg[ok][:200000])[0,1], 'median |ret-change|=%.2e' % np.median(np.abs(ret[ok]-chg[ok])))
print('members per day (2016):', member[np.searchsorted(cal2, np.datetime64('2016-01-04'))].sum())
