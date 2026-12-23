import pandas as pd, numpy as np

R=[f'RET_{i}' for i in range(1,21)]
V=[f'SIGNED_VOLUME_{i}' for i in range(1,21)]

def build(df):
    d=df.copy()
    ret=d[R].values.astype(float)
    ret=np.where(np.isnan(ret),0.0,ret)
    sig=np.nanstd(ret,axis=1); sig=np.where(sig<1e-9,1e-9,sig)
    z=ret/sig[:,None]
    out={}
    for i in range(1,6): out[f'z{i}']=z[:,i-1]
    for h in [2,3,5,10,20]: out[f'zmom{h}']=z[:,:h].mean(1)
    out['zrev_2_5']=z[:,1:5].mean(1)
    lam=0.7; w=lam**np.arange(20); w/=w.sum()
    out['zewm']=z@w
    out['vol']=np.log(sig)
    out['vol_ratio']=np.log(np.std(z[:,:5],axis=1)+1e-9)
    out['turn']=np.log(d.MEDIAN_DAILY_TURNOVER.fillna(d.MEDIAN_DAILY_TURNOVER.median())+1e-6)
    out['group']=d.GROUP.values
    vol=d[V].values.astype(float)
    vol=np.where(np.isnan(vol),np.nan,vol)
    with np.errstate(all='ignore'):
        out['sv_last']=np.nanmean(vol[:,1:4],axis=1)
        out['sv_20']=np.nanmean(vol[:,1:],axis=1)
        out['sv_chg']=out['sv_last']-out['sv_20']
    F=pd.DataFrame(out,index=d.index)
    F['t']=d.TS.values
    # features transversales (par date)
    for c in ['z1','zmom5','zmom20','zewm','sv_last','vol']:
        m=F.groupby('t')[c].transform('mean')
        F['cs_mean_'+c]=m
        F['cs_dev_'+c]=F[c]-m
        F['cs_rank_'+c]=F.groupby('t')[c].rank(pct=True)
    F['n_alloc']=F.groupby('t')['z1'].transform('size')
    F=F.drop(columns=['t'])
    return F.replace([np.inf,-np.inf],np.nan)

# =============================================================================
# Pipeline complet: features -> CV groupee par chaine temporelle -> soumission
# CV out-of-fold obtenue: 0.5265 (base rate 0.5072, benchmark public 0.5079)
# =============================================================================
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from collections import Counter, defaultdict

UP = 'data/'

def reconstruire_chronologie(X):
    """Les labels DATE_xxxx sont melanges. Les fenetres de 20 jours se chevauchent
    entre jours consecutifs, ce qui permet de retrouver l ordre reel par vote
    inter-allocations. Sert uniquement a construire des groupes de CV propres."""
    cols = [f'RET_{i}' for i in range(20, 0, -1)]
    X = X.assign(t=X.TS.str.replace('DATE_', '').astype(int))
    votes = Counter()
    for _, g in X.groupby('ALLOCATION'):
        if len(g) < 5:
            continue
        V = np.nan_to_num(g[cols].values); T = g['t'].values
        A, B = V[:, 1:], V[:, :-1]
        na, nb = np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1)
        An = A / np.where(na[:, None] == 0, 1, na[:, None])
        Bn = B / np.where(nb[:, None] == 0, 1, nb[:, None])
        S = An @ Bn.T; np.fill_diagonal(S, -9)
        k, s = S.argmax(1), S.max(1)
        for i in np.where((s > 0.995) & (na > 0) & (nb > 0))[0]:
            votes[(T[i], T[k[i]])] += 1
    best = defaultdict(lambda: (0, None))
    for (a, b), c in votes.items():
        if c > best[a][0]:
            best[a] = (c, b)
    succ = {a: b for a, (c, b) in best.items() if c >= 10}
    pred = set(succ.values())
    chains, used = [], set()
    for s0 in [a for a in succ if a not in pred]:
        ch = [s0]; used.add(s0)
        while ch[-1] in succ and succ[ch[-1]] not in used:
            ch.append(succ[ch[-1]]); used.add(ch[-1])
        chains.append(ch)
    return chains


def main():
    X  = pd.read_csv(UP + 'X_train_9xQjqvZ.csv')
    Xt = pd.read_csv(UP + 'X_test_1zTtEnD.csv')
    y  = pd.read_csv(UP + 'y_train_Ppwhaz8.csv')
    lab = (y.target.values > 0).astype(int)

    F, Ft = build(X), build(Xt)
    t = X.TS.str.replace('DATE_', '').astype(int).values
    chains = reconstruire_chronologie(X)
    cid = {d: i for i, ch in enumerate(chains) for d in ch}
    n = len(chains)
    for x in np.unique(t):
        cid.setdefault(x, n); n = max(n, cid[x] + 1)
    grp = np.array([cid[x] for x in t])
    gkf = GroupKFold(5)

    # taux de reussite historique par allocation, calcule hors-fold
    alloc = X.ALLOCATION.values
    extra = np.zeros(len(F))
    for tr, va in gkf.split(F, lab, groups=grp):
        m = pd.Series(lab[tr]).groupby(pd.Series(alloc[tr])).mean()
        extra[va] = pd.Series(alloc[va]).map(m).fillna(lab[tr].mean()).values
    F = F.assign(alloc_hit=extra)
    hit = pd.Series(lab).groupby(pd.Series(alloc)).mean()
    Ft = Ft.assign(alloc_hit=pd.Series(Xt.ALLOCATION.values).map(hit).fillna(lab.mean()).values)

    params = dict(objective='binary', learning_rate=0.03, num_leaves=15,
                  min_data_in_leaf=2000, feature_fraction=0.7, bagging_fraction=0.7,
                  bagging_freq=1, lambda_l2=10, verbosity=-1, num_threads=8)

    oofL = np.zeros(len(F)); oofR = np.zeros(len(F))
    for tr, va in gkf.split(F, lab, groups=grp):
        b = lgb.train(params, lgb.Dataset(F.iloc[tr], label=lab[tr]), num_boost_round=2000,
                      valid_sets=[lgb.Dataset(F.iloc[va], label=lab[va])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        oofL[va] = b.predict(F.iloc[va], num_iteration=b.best_iteration)
        s = StandardScaler().fit(F.iloc[tr].fillna(0))
        lr = LogisticRegression(C=0.05, max_iter=1000).fit(s.transform(F.iloc[tr].fillna(0)), lab[tr])
        oofR[va] = lr.predict_proba(s.transform(F.iloc[va].fillna(0)))[:, 1]

    W = 0.6
    oof = W * oofL + (1 - W) * oofR
    print('base rate       %.4f' % lab.mean())
    print('sign(RET_1)     %.4f' % ((np.nan_to_num(X.RET_1.values) > 0).astype(int) == lab).mean())
    print('CV blend        %.4f' % (((oof > .5).astype(int) == lab).mean()))

    preds = [lgb.train({**params, 'seed': s, 'bagging_seed': s, 'feature_fraction_seed': s},
                       lgb.Dataset(F, label=lab), num_boost_round=220).predict(Ft) for s in range(5)]
    s = StandardScaler().fit(F.fillna(0))
    lr = LogisticRegression(C=0.05, max_iter=1000).fit(s.transform(F.fillna(0)), lab)
    pfin = W * np.mean(preds, 0) + (1 - W) * lr.predict_proba(s.transform(Ft.fillna(0)))[:, 1]

    sub = pd.DataFrame({'ROW_ID': Xt.ROW_ID.values, 'prediction': (pfin > 0.5).astype(int)})
    sub.to_csv('submission_qrt.csv', index=False)
    print('soumission ecrite, part de 1 =', round(sub.prediction.mean(), 3))


if __name__ == '__main__':
    main()
