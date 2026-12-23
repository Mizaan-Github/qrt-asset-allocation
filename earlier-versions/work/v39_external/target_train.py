"""Target evaluation restricted to the four allowed TRAIN chains."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import csv
import hashlib
import json
import warnings
from pathlib import Path
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from target_features import B, W, FEATURE_NAMES, build_features

POLICY = B / 'target_train_policy.json'

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def selected_labels(ids):
    """Only interpret target values whose ROW_ID is explicitly permitted."""
    wanted = set(map(int, ids))
    assert not ({0, 1} & wanted)
    found = {}
    with open('data/y_train_Ppwhaz8.csv', newline='') as f:
        reader = csv.reader(f)
        assert next(reader) == ['ROW_ID', 'target']
        for fields in reader:
            rid = int(fields[0])
            if rid in wanted:
                assert rid not in found
                found[rid] = float(fields[1])
    assert set(found) == wanted
    y = np.array([found[int(i)] for i in ids])
    assert np.isfinite(y).all()
    return y

def estimator():
    return LogisticRegression(penalty='l2', C=1.0, fit_intercept=False,
                              solver='lbfgs', max_iter=1000, tol=1e-8,
                              class_weight=None)

def metrics(d):
    t = d.target.to_numpy() > 0
    b = d.ret1.to_numpy() > 0
    f = d.factor_prediction.to_numpy() > 0
    p = d.oof_probability.to_numpy() > .5
    correct = p == t
    baseline_correct = b == t
    factor_correct = f == t
    return dict(rows=len(d), dates=int(d.TS.nunique()),
                ret1_accuracy=float(np.mean(baseline_correct)),
                pure_factor_accuracy=float(np.mean(factor_correct)),
                calibrated_accuracy=float(np.mean(correct)),
                calibrated_vs_ret1=dict(changes=int(np.sum(p != b)),
                    wins=int(np.sum(correct & ~baseline_correct)),
                    losses=int(np.sum(~correct & baseline_correct)),
                    net=int(np.sum(correct.astype(int) - baseline_correct.astype(int))),
                    accuracy_gain=float(np.mean(correct.astype(int) - baseline_correct.astype(int)))),
                factor_vs_ret1=dict(changes=int(np.sum(f != b)),
                    wins=int(np.sum(factor_correct & ~baseline_correct)),
                    losses=int(np.sum(~factor_correct & baseline_correct)),
                    net=int(np.sum(factor_correct.astype(int) - baseline_correct.astype(int)))))

def paired_bootstrap(d):
    q = d.copy()
    truth = q.target.to_numpy() > 0
    b = (q.ret1.to_numpy() > 0) == truth
    p = (q.oof_probability.to_numpy() > .5) == truth
    f = (q.factor_prediction.to_numpy() > 0) == truth
    q['cal_gain'] = p.astype(int) - b.astype(int)
    q['factor_gain'] = f.astype(int) - b.astype(int)
    z = []
    for _, c in q.groupby('chain'):
        a = c.groupby('block').agg(cal_gain=('cal_gain', 'sum'), factor_gain=('factor_gain', 'sum'), count=('ROW_ID', 'count'))
        z.append(a.to_numpy(dtype=float))
    rng = np.random.default_rng(39002)
    dist = []
    for _ in range(2000):
        s = np.sum([a[rng.integers(len(a), size=len(a))].sum(0) for a in z], axis=0)
        dist.append(s[:2] / s[2])
    dist = np.array(dist)
    return dict(blocks=sum(len(a) for a in z), chains=len(z),
                calibrated_gain_interval95=np.quantile(dist[:, 0], [.025, .975]).tolist(),
                pure_factor_gain_interval95=np.quantile(dist[:, 1], [.025, .975]).tolist(),
                limitation='Four TRAIN chains, 20-session blocks; does not estimate private-test uncertainty.')

def main():
    policy = json.loads(POLICY.read_text())
    assert policy['allowed_roles_for_evaluation'] == ['TRAIN']
    df, coverage = build_features('TRAIN')
    assert sorted(df.chain.unique()) == [1, 6, 7, 10]
    df.to_csv(B / 'target_train_features.csv.gz', index=False)
    # Freeze feature hashes and interpretation before any selected label values.
    freeze = dict(policy_sha256=digest(POLICY), script_sha256=digest(__file__),
                  feature_script_sha256=digest(B / 'target_features.py'),
                  features_sha256=digest(B / 'target_train_features.csv.gz'),
                  calendar_sha256=digest(W / policy['calendar']),
                  market_sha256=digest(B / 'market_returns.csv'),
                  date_map_sha256=digest(W / 'work/v38_calendar/factor_date_map.csv'),
                  permitted_label_ids_sha256=hashlib.sha256(df.ROW_ID.to_numpy(dtype=np.int64).tobytes()).hexdigest(),
                  role='TRAIN', rows=len(df), coverage=coverage)
    (B / 'target_train_freeze.json').write_text(json.dumps(freeze, indent=2))
    df['target'] = selected_labels(df.ROW_ID)
    y = (df.target.to_numpy() > 0).astype(int)
    x = df[FEATURE_NAMES].to_numpy(dtype=float)
    df['oof_probability'] = np.nan
    folds = []
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for held in [1, 6, 7, 10]:
            valid = df.chain.to_numpy() == held
            model = estimator().fit(x[~valid], y[~valid])
            df.loc[valid, 'oof_probability'] = model.predict_proba(x[valid])[:, 1]
            folds.append(dict(heldout_chain=held, training_rows=int((~valid).sum()),
                              heldout_rows=int(valid.sum()), coefficient=model.coef_[0].tolist(),
                              iterations=int(model.n_iter_[0])))
    assert np.isfinite(df.oof_probability).all()
    result = dict(all=metrics(df), by_chain={str(g): metrics(q) for g, q in df.groupby('chain')},
                  by_group={str(g): metrics(q) for g, q in df.groupby('GROUP')},
                  by_chain_group={str(c) + ':' + str(g): metrics(q) for (c, g), q in df.groupby(['chain', 'GROUP'])},
                  paired_bootstrap=paired_bootstrap(df), folds=folds)
    positive_chains = sum(r['calibrated_vs_ret1']['net'] > 0 for r in result['by_chain'].values())
    gate = result['all']['calibrated_vs_ret1']['net'] > 0 and positive_chains >= 3
    result['gate'] = dict(passed=bool(gate), positive_chains=int(positive_chains),
                          criterion='Pooled calibrated net>0 and at least3of4 held-out TRAIN chain net>0',
                          dev_or_final_labels_evaluated=False)
    df.to_csv(B / 'target_train_oof.csv.gz', index=False)
    (B / 'target_train_results.json').write_text(json.dumps(result, indent=2))
    if gate:
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            model = estimator().fit(x, y)
        frozen_model = dict(feature_names=FEATURE_NAMES, coefficients=model.coef_[0].tolist(),
                            intercept=0.0, probability='expit(X @ coefficients)', threshold=0.5,
                            decision='strictly greater than threshold', training_rows=len(df),
                            training_chains=[1, 6, 7, 10], policy_sha256=freeze['policy_sha256'],
                            training_features_sha256=freeze['features_sha256'],
                            factor_returns_sha256=freeze['market_sha256'],
                            calendar_sha256=freeze['calendar_sha256'],
                            iterations=int(model.n_iter_[0]), frozen_before_dev_final_labels=True)
        (B / 'target_frozen_model.json').write_text(json.dumps(frozen_model, indent=2))
    print(json.dumps({k: result[k] for k in ['all', 'by_chain', 'by_group', 'paired_bootstrap', 'gate']}, indent=2), flush=True)

if __name__ == '__main__':
    main()
