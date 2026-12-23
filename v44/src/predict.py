"""D2 (toutes rotations) puis D2F (rotation >= 0,05) sur les lignes dont le jour cible n'est lu dans aucune fenêtre.
Usage : python3 predict.py GROUPE [--controle]     (GROUPE = 3 Corée, 4 Chine)
--controle : contrôle sans cible, on retire un jour connu (RET_1, 5, 10, 16, 20) et on le prédit."""
import sys, json, warnings, numpy as np, pandas as pd
import common as C, d2 as D, flux as FL
warnings.filterwarnings('ignore', category=RuntimeWarning)
g = int(sys.argv[1]); TO_MIN = 0.05
x, mp = C.load_xtest()
z = np.load(f'{C.CACHE}/panel_g{g}.npz', allow_pickle=False)
dates, ret, mem = z['dates'].astype('datetime64[D]'), z['ret'], z['member']
F, meta = FL.build(dates, ret, mem)
P = D.Panel(dates, ret, lambda d: np.where(mem[min(np.searchsorted(dates, d, side='right') - 1, len(mem) - 1)])[0])
native = C.native_calendar(g).astype('datetime64[D]')
pos = dict(zip(mp.TS, mp.position))
def extra(days):
    i = np.searchsorted(dates, days); ok = i < len(dates); ok[ok] &= dates[i[ok]] == days[ok]
    f = np.zeros((len(days), 9)); f[ok] = F[i[ok]]; return np.nan_to_num(f)
xg = x[x.GROUP == g]; fast = xg.MEDIAN_DAILY_TURNOVER >= TO_MIN
if '--controle' in sys.argv:
    truth = xg.set_index('ROW_ID'); res = {}
    for k in (1, 5, 10, 16, 20):
        a = pd.concat([D.d2_block(x, mp, g, p, P, native, drop=k) for p in range(len(mp))])
        b = pd.concat([D.d2_block(x, mp, g, p, P, native, drop=k, extra=extra, rows=set(xg.ROW_ID[fast])) for p in range(len(mp))])
        t = truth[f'RET_{k}']; ok = lambda s: (((s > 0) == (t.reindex(s.index) > 0)))[t.reindex(s.index).notna()]
        A, B = ok(a), ok(b); A2 = A.reindex(B.index)
        res[f'RET_{k}'] = dict(n=len(A), D2=float(A.mean()), n_rapides=len(B), D2_rapides=float(A2.mean()), D2F_rapides=float(B.mean()))
        print(k, res[f'RET_{k}'], flush=True)
    json.dump(res, open(f'{C.OUT}/controle_sans_cible_g{g}.json', 'w'), indent=1); sys.exit()
A, B = [], []
for r in C.blocks():
    if r['action'] != 'outside_source_RET1' or r['group'] != g: continue
    succ = set(x[x.TS == r['successor']].ALLOCATION)
    m = (xg.TS == r['date']) & xg.ALLOCATION.isin(succ)
    A.append(D.d2_block(x, mp, g, pos[r['date']], P, native, rows=set(xg.ROW_ID[m])))
    if (m & fast).any(): B.append(D.d2_block(x, mp, g, pos[r['date']], P, native, rows=set(xg.ROW_ID[m & fast]), extra=extra))
d = pd.DataFrame({'d2': pd.concat(A)}); d['d2f'] = pd.concat(B); d['score'] = d.d2f.fillna(d.d2)
d.index.name = 'ROW_ID'; d.sort_index().to_csv(f'{C.OUT}/scores_g{g}.csv')
json.dump(meta, open(f'{C.OUT}/constantes_flux_g{g}.json', 'w'), indent=1)
for v, col in (('v42', 'd2'), ('v44', 'score')):
    ref = C.sub(C.find(f'*submission_qrt_{v}*')).reindex(d.index)
    print(f'groupe {g} : {len(d)} lignes, accord {col} avec {v} : {((d[col] > 0).astype(int) == ref).mean():.4f}')
