"""Panneau coréen : 200 premières capitalisations du KOSPI chaque jour, depuis les fichiers annuels marcap
(FinanceData/marcap, marcap-AAAA.csv.gz ou .parquet).
Usage : python3 build_kr.py DOSSIER_MARCAP CHEMIN_CACHE
ATTENTION : réécrit sans avoir pu être exécuté sur les vraies données (dépôt inaccessible le 23/12/2026)."""
import sys, glob, os, numpy as np, pandas as pd
src, out = sys.argv[1], sys.argv[2]
files = [f for f in sorted(glob.glob(f'{src}/marcap-*')) if int(os.path.basename(f)[7:11]) >= 2007]
assert files, 'aucun fichier marcap-AAAA trouvé'
L = []
for f in files:
    d = pd.read_parquet(f) if f.endswith('.parquet') else pd.read_csv(f, dtype={'Code': str}, low_memory=False)
    d = d.rename(columns={'ChagesRatio': 'ChangesRatio'})       # faute d'orthographe présente dans la source
    d = d[d.Market.astype(str).str.startswith('KOSPI')]
    L.append(d[['Date', 'Code', 'ChangesRatio', 'Marcap']])
d = pd.concat(L); d['Date'] = pd.to_datetime(d.Date); d = d.drop_duplicates(['Date', 'Code'])
ret = d.pivot(index='Date', columns='Code', values='ChangesRatio').astype(float) / 100   # variation officielle KRX, en %
cap = d.pivot(index='Date', columns='Code', values='Marcap').astype(float).reindex_like(ret)
member = (cap.rank(axis=1, ascending=False, method='first') <= 200).to_numpy()
keep = member.any(0)
np.savez_compressed(f'{out}/panel_g3.npz', dates=ret.index.values.astype('datetime64[D]'),
                    ret=ret.to_numpy(np.float32)[:, keep], member=member[:, keep], codes=ret.columns.to_numpy(str)[keep])
print('KR', ret.shape, 'titres retenus', int(keep.sum()), ret.index.min().date(), ret.index.max().date())
