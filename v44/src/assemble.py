"""Assemblage. Base = CSV v43 (couche gelée), puis lignes recalculées de chaque groupe disponible (scores_g3, scores_g4).
Rien n'est repris du CSV v44 : il sert uniquement de point de comparaison."""
import os, json, hashlib, pandas as pd
import common as C
EXCLU = {'DATE_2587'}   # bloc chinois que v42 avait laissé presque tel quel ; cause non retrouvée, choix fait en regardant v42
x, _ = C.load_xtest(); X = x.set_index('ROW_ID')
base = C.sub(C.find('*submission_qrt_v43*')); ref = C.sub(C.find('*submission_qrt_v44*')); new = base.copy(); n = {}
for g in (3, 4):
    f = f'{C.OUT}/scores_g{g}.csv'
    if not os.path.exists(f): n[g] = 0; continue
    s = pd.read_csv(f, index_col=0).score; s = s[~X.TS.reindex(s.index).isin(EXCLU)] if g == 4 else s
    new.loc[s.index] = (s > 0).astype(int); n[g] = len(s)
sample = pd.read_csv(C.find('*sample_submission*'))
c = pd.DataFrame({'ROW_ID': sample.ROW_ID, 'prediction': new.reindex(sample.ROW_ID).to_numpy()})
assert len(c) == 31870 and c.ROW_ID.is_unique and c.prediction.isin([0, 1]).all(); c.prediction = c.prediction.astype(int)
p = f'{C.OUT}/v44_recreee_partielle.csv'; c.to_csv(p, index=False)
diff = new != ref.reindex(new.index); G = X.GROUP.reindex(new.index)
rep = dict(sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest(), lignes_recalculees=n,
           ecarts_avec_v44=int(diff.sum()), ecarts_par_groupe={int(k): int(diff[G == k].sum()) for k in (1, 2, 3, 4)},
           ecarts_v43_v44=int((base != ref.reindex(base.index)).sum()))
json.dump(rep, open(f'{C.OUT}/rapport_assemblage.json', 'w'), indent=1); print(json.dumps(rep, indent=1))
