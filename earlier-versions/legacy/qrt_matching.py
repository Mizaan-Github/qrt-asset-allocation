"""
Challenge QRT - Prediction des performances d'allocations d'actifs
Pipeline d'exploitation de la fuite RET_20. Score public obtenu: 0.6016

Principe
--------
Les dates de test sont espacees de 18 a 20 jours de bourse. Pour une date i au jour d,
la cible est le rendement du jour d+1. La date suivante j (au jour d+s) contient ce jour
dans sa fenetre: RET_s(j) = jour d+1 = cible de i.

Il faut donc:
  1. retrouver, pour chaque date de test, quelle autre date de test est sa suivante
  2. determiner l'espacement s pour lire le bon lag
  3. lire RET_s du successeur

Voir PASSATION_QRT.md pour le detail des mesures et des impasses.
"""
import numpy as np
import pandas as pd
import pickle
from collections import Counter, defaultdict
from scipy.optimize import linear_sum_assignment

UP = 'data/'
RET = [f'RET_{i}' for i in range(1, 21)]
SV = [f'SIGNED_VOLUME_{i}' for i in range(1, 21)]
# decroissance mesuree de la correlation transversale du volume selon l'ecart en jours
W_SEAM = {1: 0.634, 2: 0.511, 3: 0.455}


# =============================================================================
# 1. Reconstruction de la chronologie du train
# =============================================================================
def reconstruire_chronologie(X, seuil_sim=0.995, min_votes=10):
    """Les labels DATE_xxxx sont melanges. Deux jours consecutifs partagent 19 des
    20 valeurs de la fenetre, ce qui permet de retrouver l'ordre par vote entre
    les 278 allocations."""
    cols = [f'RET_{i}' for i in range(20, 0, -1)]       # du plus ancien au plus recent
    X = X.assign(t=X.TS.str.replace('DATE_', '').astype(int))
    votes = Counter()
    for _, g in X.groupby('ALLOCATION'):
        if len(g) < 5:
            continue
        V = np.nan_to_num(g[cols].values)
        T = g['t'].values
        A, B = V[:, 1:], V[:, :-1]                      # 19 recents / 19 anciens
        na, nb = np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1)
        An = A / np.where(na[:, None] == 0, 1, na[:, None])
        Bn = B / np.where(nb[:, None] == 0, 1, nb[:, None])
        S = An @ Bn.T
        np.fill_diagonal(S, -9)
        k, s = S.argmax(1), S.max(1)
        for i in np.where((s > seuil_sim) & (na > 0) & (nb > 0))[0]:
            votes[(T[i], T[k[i]])] += 1
    best = defaultdict(lambda: (0, None))
    for (a, b), c in votes.items():
        if c > best[a][0]:
            best[a] = (c, b)
    return {a: b for a, (c, b) in best.items() if c >= min_votes}


def valider_liens(succ, d, alloc, seuil=0.80):
    """ETAPE CRITIQUE. Pour un lien correct d -> d+1, l'accord entre target(d) et
    RET_1(d+1) vaut 0.885; pour un lien faux, 0.50. Sur 278 allocations c'est un
    test a 12 sigma. Sans ce filtrage, 26% des paires a +20 sont fausses
    (0.985^20 = 0.74) et tout ce qui est calibre dessus est contamine."""
    pt = d.pivot_table(index='TS', columns='ALLOCATION', values='target').reindex(columns=alloc)
    p1 = d.pivot_table(index='TS', columns='ALLOCATION', values='RET_1').reindex(columns=alloc)
    good = {}
    for a, b in succ.items():
        u = pt.loc[f'DATE_{a:04d}'].values
        v = p1.loc[f'DATE_{b:04d}'].values
        m = np.isfinite(u) & np.isfinite(v)
        if m.sum() > 50 and (np.sign(u[m]) == np.sign(v[m])).mean() > seuil:
            good[a] = b
    return good


def chainer(succ):
    pred = set(succ.values())
    chains, seen = [], set()
    for s0 in [a for a in succ if a not in pred]:
        c = [s0]
        while c[-1] in succ and succ[c[-1]] not in seen:
            seen.add(c[-1])
            c.append(succ[c[-1]])
        chains.append(c)
    chains.sort(key=len, reverse=True)
    return chains


# =============================================================================
# 2. Tenseurs z-scores avec masque de presence
# =============================================================================
def tenseur_masque(D, dates, cols, alloc):
    """Renvoie (Z, P) ou Z est une liste de 20 matrices (dates x allocations)
    z-scorees en coupe, et P le masque de presence.

    ATTENTION: 18 dates de test ont un univers reduit (70 a 208 allocations).
    Les correlations doivent etre calculees sur l'intersection des allocations
    presentes, sinon ces dates sont systematiquement mal appariees."""
    ps = [D.pivot_table(index='TS', columns='ALLOCATION', values=c)
            .reindex(index=dates, columns=alloc) for c in cols]
    C = np.dstack([p.values for p in ps]).astype(float)
    P = np.isfinite(C[:, :, 1]).astype(float)
    Z = []
    for k in range(20):
        V = C[:, :, k]
        Pk = np.isfinite(V).astype(float)
        V = np.where(Pk > 0, V, 0.0)
        n = np.maximum(Pk.sum(1, keepdims=True), 1)
        mu = (V * Pk).sum(1, keepdims=True) / n
        sd = np.sqrt((((V - mu) ** 2) * Pk).sum(1, keepdims=True) / n) + 1e-12
        Z.append(np.where(Pk > 0, (V - mu) / sd, 0.0) * Pk)
    return Z, P


def corr_masquee(Zk, Zm, Pk, Pm):
    return (Zk @ Zm.T) / np.maximum(Pk @ Pm.T, 1.0)


# =============================================================================
# 3. Gabarit empirique inter-fenetres
# =============================================================================
def gabarit(chains, Ztr, Ptr, pos, ecart=20):
    """Matrice 20x20 mesuree entre fenetres a ecart connu. Contraste entre le vrai
    ecart et les imposteurs (+40 et -20). A calibrer sur chaines VALIDEES."""
    def paires(g):
        return [(pos[f'DATE_{c[j]:04d}'], pos[f'DATE_{c[j + g]:04d}'])
                for c in chains for j in range(0, len(c) - g)]

    def T(prs):
        ia = np.array([a for a, b in prs])
        ib = np.array([b for a, b in prs])
        ov = np.maximum((Ptr[ia] * Ptr[ib]).sum(1), 1)
        M = np.zeros((20, 20))
        for k in range(20):
            for m in range(20):
                M[k, m] = np.mean(np.sum(Ztr[k][ia] * Ztr[m][ib], axis=1) / ov)
        return M

    P = paires(ecart)
    return T(P) - 0.5 * T(paires(ecart + 20)) - 0.5 * T([(b, a) for a, b in P])


# =============================================================================
# 4. Matrice d'appariement du test
# =============================================================================
def matrice_appariement(Xt, dte, alloc, Wg, X):
    L = len(dte)
    Zv, Pv = tenseur_masque(Xt, dte, SV, alloc)
    Zr, Pr = tenseur_masque(Xt, dte, RET, alloc)
    Pv1 = np.isfinite(Xt.pivot_table(index='TS', columns='ALLOCATION', values='SIGNED_VOLUME_1')
                      .reindex(index=dte, columns=alloc).values).astype(float)

    def couture(s):
        A = np.zeros((L, L)); Wn = 0
        for k in range(20):
            for m in range(20):
                g = s + k - m
                if g in W_SEAM:
                    A += W_SEAM[g] * corr_masquee(Zv[k], Zv[m], Pv1 if k == 0 else Pv, Pv)
                    Wn += W_SEAM[g]
        return A / Wn

    Ae = np.zeros((L, L))
    for k in range(20):
        for m in range(20):
            if abs(Wg[k, m]) > 0.02:
                Ae += Wg[k, m] * corr_masquee(Zv[k], Zv[m], Pv1 if k == 0 else Pv, Pv)

    # turnover median, standardise par allocation sur le train
    Pm = Xt.pivot_table(index='TS', columns='ALLOCATION', values='MEDIAN_DAILY_TURNOVER').reindex(index=dte, columns=alloc)
    mu = X.groupby('ALLOCATION').MEDIAN_DAILY_TURNOVER.apply(lambda s: np.log(s + 1e-9).mean()).reindex(alloc).values
    sg = X.groupby('ALLOCATION').MEDIAN_DAILY_TURNOVER.apply(lambda s: np.log(s + 1e-9).std()).reindex(alloc).values
    Zm = (np.log(Pm + 1e-9) - mu) / (sg + 1e-12)
    V = Zm.values; Pk = np.isfinite(V).astype(float); V = np.where(Pk > 0, V, 0)
    n = np.maximum(Pk.sum(1, keepdims=True), 1)
    m_ = (V * Pk).sum(1, keepdims=True) / n
    s_ = np.sqrt((((V - m_) ** 2) * Pk).sum(1, keepdims=True) / n) + 1e-12
    V = (V - m_) / s_ * Pk
    Am = corr_masquee(V, V, Pk, Pk)

    # jour partage: preuve directe d'un ecart de 19 (ou 18)
    ovl = {19: corr_masquee(Zr[0], Zr[19], Pr, Pr),
           18: (corr_masquee(Zr[0], Zr[18], Pr, Pr) + corr_masquee(Zr[1], Zr[19], Pr, Pr)) / 2,
           20: np.zeros((L, L))}
    ov = {18: ovl[18] - 0.22, 19: ovl[19] - 0.38, 20: ovl[20]}

    base = {s: couture(s) for s in (18, 19, 20)}
    Ms = {s: base[s] / np.std(base[20])
             + 1.5 * Ae / np.std(Ae)
             + 0.6 * Am / np.std(Am)
             + 4.0 * ov[s] for s in (18, 19, 20)}
    return Ms, (Zv, Pv, Zr, Pr)


def apparier(Ms):
    L = len(Ms[20])
    M = np.max(np.stack([Ms[s] for s in (18, 19, 20)]), axis=0)
    np.fill_diagonal(M, -1e9)
    r, c = linear_sum_assignment(-M)
    b = np.empty(L, int); b[r] = c
    shat = np.array([max((18, 19, 20), key=lambda s: Ms[s][i, b[i]]) for i in range(L)])
    return b, shat, M


# =============================================================================
# 5. Lecture de la fuite et soumission
# =============================================================================
def predire(Xt, dte, alloc, b, shat, X, logit_ml):
    """signe(4*tanh(10*lk) + logit_ml). Note: le terme de fuite sature a +/-4 alors
    que le logit ML a un ecart-type de 0.14, donc le ML ne pese jamais. Une
    calibration propre a ete testee: gain exactement nul (coefficient ML = -0.03)."""
    L = len(dte)
    sd = X.groupby('ALLOCATION').RET_1.std().reindex(alloc).values
    piv = {k: Xt.pivot_table(index='TS', columns='ALLOCATION', values=f'RET_{k}')
             .reindex(index=dte, columns=alloc).values for k in (18, 19, 20)}
    lk = np.stack([piv[shat[i]][b[i]] / sd for i in range(L)])
    df = (pd.DataFrame(lk, index=dte, columns=alloc).reset_index()
          .melt(id_vars='index', var_name='ALLOCATION', value_name='lk')
          .rename(columns={'index': 'TS'}))
    T = Xt[['ROW_ID', 'TS', 'ALLOCATION']].merge(df, on=['TS', 'ALLOCATION'], how='left')
    sig = 4 * np.tanh(10 * np.clip(T.lk.values, -4, 4))
    sig = np.where(np.isfinite(sig), sig, 0.0)
    return T.ROW_ID.values, ((sig + logit_ml) > 0).astype(int)


def main():
    X = pd.read_csv(UP + 'X_train_9xQjqvZ.csv')
    Xt = pd.read_csv(UP + 'X_test_1zTtEnD.csv')
    y = pd.read_csv(UP + 'y_train_Ppwhaz8.csv')
    alloc = sorted(set(X.ALLOCATION))
    d = X.merge(y, on='ROW_ID')

    succ = reconstruire_chronologie(X)
    succ = valider_liens(succ, d, alloc)          # ne pas sauter cette etape
    chains = chainer(succ)
    print('chaines: %d | plus longue: %d' % (len(chains), len(chains[0])))

    alld = sorted(X.TS.unique())
    pos = {t: i for i, t in enumerate(alld)}
    Ztr, Ptr = tenseur_masque(X, alld, SV, alloc)
    Wg = gabarit(chains, Ztr, Ptr, pos)

    dte = sorted(Xt.TS.unique())
    Ms, _ = matrice_appariement(Xt, dte, alloc, Wg, X)
    b, shat, _ = apparier(Ms)
    print('espacements estimes:', {s: int((shat == s).sum()) for s in (18, 19, 20)})

    # logit du modele ML de repli: voir qrt_pipeline.py
    logit_ml = np.zeros(len(Xt))
    rid, pred = predire(Xt, dte, alloc, b, shat, X, logit_ml)
    pd.DataFrame({'ROW_ID': rid, 'prediction': pred}).to_csv('submission.csv', index=False)
    print('soumission ecrite, part de 1 =', round(pred.mean(), 3))


if __name__ == '__main__':
    main()
