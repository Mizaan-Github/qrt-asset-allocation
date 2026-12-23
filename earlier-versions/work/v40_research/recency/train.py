"""Fixed recency TRAIN experiment; no DEV/FINAL labels or predictions are read."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from features import B, W, FEATURE_NAMES, build_train_features
sys.path.insert(0, str(B.parent/'multifactor'))
from logistic import fit_logistic, predict_proba

V39 = W/'work/v39_external'
OLD_NAMES = ['scaled_RET1','scaled_factor_next','group1','group2','group3','group4']

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def metrics(q):
    y = q.target.to_numpy() > 0
    old = q.reference_probability.to_numpy() > .5
    new = q.probability.to_numpy() > .5
    oc,nc = old==y,new==y
    return dict(rows=len(q),dates=int(q.TS.nunique()),eligible_rows=int(q.eligible.sum()),
                reference_accuracy=float(oc.mean()),candidate_accuracy=float(nc.mean()),
                changes=int((new!=old).sum()),wins=int((nc&~oc).sum()),losses=int((~nc&oc).sum()),
                net=int(nc.sum()-oc.sum()),gain=float(nc.mean()-oc.mean()))

def bootstrap(q):
    q=q.copy()
    y=q.target.to_numpy()>0
    q['gain']=((q.probability.to_numpy()>.5)==y).astype(int)-((q.reference_probability.to_numpy()>.5)==y).astype(int)
    strata=[a.groupby('block').agg(gain=('gain','sum'),count=('ROW_ID','size')).to_numpy(float)
            for _,a in q.groupby('chain')]
    rng=np.random.default_rng(40040)
    dist=[]
    for _ in range(2000):
        total=np.sum([a[rng.integers(len(a),size=len(a))].sum(0) for a in strata],axis=0)
        dist.append(total[0]/total[1])
    return dict(blocks=sum(len(a) for a in strata),chains=len(strata),draws=2000,seed=40040,
                gain_interval95=np.quantile(dist,[.025,.975]).tolist(),
                gain_interval97_5=np.quantile(dist,[.0125,.9875]).tolist(),
                selection_adjustment='97.5 percent interval for two fixed candidates, per root protocol',
                limitation='Four historical TRAIN chains only; this is not private-test uncertainty')

def main():
    policy=json.loads((B/'policy.json').read_text())
    protocol=json.loads((B.parent/'protocol.json').read_text())
    assert policy['allowed_roles']==['TRAIN'] and policy['train_chains']==[1,6,7,10]
    df,coverage=build_train_features()
    assert sorted(df.chain.unique())==[1,6,7,10] and df.role.eq('TRAIN').all()
    assert len(df)==92776 and df.ROW_ID.is_unique
    df.to_csv(B/'features_train.csv.gz',index=False)
    freeze=dict(policy_sha256=digest(B/'policy.json'),root_protocol_sha256=digest(B.parent/'protocol.json'),
                feature_code_sha256=digest(B/'features.py'),solver_code_sha256=digest(B.parent/'multifactor/logistic.py'),
                train_code_sha256=digest(__file__),features_sha256=digest(B/'features_train.csv.gz'),
                v39_oof_sha256=digest(V39/'target_train_oof.csv.gz'),
                calendar_sha256=digest(W/'work/v38_calendar/calendars_corrected_2025.npz'),
                date_map_sha256=digest(W/'work/v38_calendar/factor_date_map.csv'),
                market_returns_sha256=digest(V39/'market_returns.csv'),coverage=coverage,
                candidate_label_access_before_freeze=False)
    (B/'freeze.json').write_text(json.dumps(freeze,indent=2))
    print('Features frozen before reading TRAIN labels',flush=True)
    ref=pd.read_csv(V39/'target_train_oof.csv.gz')
    assert sorted(ref.chain.unique())==[1,6,7,10] and ref.role.eq('TRAIN').all() and ref.ROW_ID.is_unique
    q=df.merge(ref[['ROW_ID','target','oof_probability']],on='ROW_ID',validate='one_to_one')
    assert set(q.ROW_ID)==set(ref.ROW_ID) and len(q)==92776
    q.rename(columns={'oof_probability':'reference_probability'},inplace=True)
    q=q.sort_values('ROW_ID').reset_index(drop=True)
    ref_aligned=ref.set_index('ROW_ID').loc[q.ROW_ID]
    old_feature_delta=float(np.max(np.abs(q[OLD_NAMES].to_numpy(float)-ref_aligned[OLD_NAMES].to_numpy(float))))
    assert old_feature_delta==0
    old_folds={a['heldout_chain']:a for a in json.loads((V39/'target_train_results.json').read_text())['folds']}
    y=(q.target.to_numpy()>0).astype(int)
    old_x=q[OLD_NAMES].to_numpy(float)
    parity=[]
    for held in [1,6,7,10]:
        mask=q.chain.to_numpy()==held
        w,detail=fit_logistic(old_x[~mask],y[~mask])
        p=predict_proba(old_x[mask],w)
        prior=q.loc[mask,'reference_probability'].to_numpy()
        record=dict(heldout_chain=held,coefficient_maxabs_delta=float(np.max(np.abs(w-old_folds[held]['coefficient']))),
                    probability_maxabs_delta=float(np.max(np.abs(p-prior))),
                    prediction_disagreements=int(((p>.5)!=(prior>.5)).sum()),solver=detail)
        assert record['prediction_disagreements']==0 and record['probability_maxabs_delta']<1e-6
        parity.append(record)
    (B/'numerical_parity.json').write_text(json.dumps(dict(passed=True,baseline_feature_maxabs_delta=old_feature_delta,folds=parity),indent=2))
    print('Exact baseline features and solver prediction parity passed',flush=True)
    q['probability']=q.reference_probability
    eligible=q.eligible.to_numpy(bool)
    x=q[FEATURE_NAMES].to_numpy(float)
    folds=[]
    for held in [1,6,7,10]:
        valid=(q.chain.to_numpy()==held)&eligible
        train=(q.chain.to_numpy()!=held)&eligible
        w,detail=fit_logistic(x[train],y[train])
        q.loc[valid,'probability']=predict_proba(x[valid],w)
        folds.append(dict(heldout_chain=held,train_rows=int(train.sum()),validation_rows=int(valid.sum()),coefficients=w.tolist(),solver=detail))
    result=dict(all=metrics(q),by_chain={str(k):metrics(a) for k,a in q.groupby('chain')},
                by_group={str(k):metrics(a) for k,a in q.groupby('GROUP')},
                covered_only=metrics(q[q.eligible]),bootstrap=bootstrap(q),folds=folds)
    positive=sum(a['net']>0 for a in result['by_chain'].values())
    passed=result['all']['net']>0 and positive>=3 and result['bootstrap']['gain_interval97_5'][0]>0
    result['gate']=dict(passed=bool(passed),positive_chains=int(positive),rule=protocol['training_gate'],
                        dev_final_labels_accessed=False,no_public_score_used=True)
    q.to_csv(B/'oof_train.csv.gz',index=False)
    (B/'results.json').write_text(json.dumps(result,indent=2))
    if passed:
        w,detail=fit_logistic(x[eligible],y[eligible])
        model=dict(feature_names=FEATURE_NAMES,coefficients=w.tolist(),intercept=0,threshold=.5,
                   decision='strictly probability>0.5, equivalently logit>0',train_rows=int(eligible.sum()),
                   chains=[1,6,7,10],policy_sha256=freeze['policy_sha256'],root_protocol_sha256=freeze['root_protocol_sha256'],
                   features_sha256=freeze['features_sha256'],frozen_before_dev_final_labels=True,solver=detail)
        (B/'frozen_model.json').write_text(json.dumps(model,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    main()
