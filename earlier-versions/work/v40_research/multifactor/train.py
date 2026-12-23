"""One frozen four-factor model, four TRAIN chains only, never DEV/FINAL."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from features import B, W, V39, FEATURE_NAMES, build_role
from logistic import fit_logistic, predict_proba


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(q):
    y = q.target.to_numpy() > 0
    b = q.reference_probability.to_numpy() > .5
    p = q.probability.to_numpy() > .5
    bc, pc = b == y, p == y
    return dict(rows=len(q), dates=int(q.TS.nunique()), eligible_rows=int(q.eligible.sum()),
                reference_accuracy=float(bc.mean()), candidate_accuracy=float(pc.mean()),
                changes=int((p != b).sum()), wins=int((pc & ~bc).sum()), losses=int((~pc & bc).sum()),
                net=int(pc.sum() - bc.sum()), gain=float(pc.mean() - bc.mean()))


def bootstrap(df):
    q = df.copy()
    y = q.target.to_numpy() > 0
    q['gain'] = ((q.probability.to_numpy() > .5) == y).astype(int) - ((q.reference_probability.to_numpy() > .5) == y).astype(int)
    strata = [a.groupby('block').agg(gain=('gain', 'sum'), count=('ROW_ID', 'size')).to_numpy(float)
              for _, a in q.groupby('chain')]
    rng = np.random.default_rng(40001)
    dist = []
    for _ in range(2000):
        total = np.sum([a[rng.integers(len(a), size=len(a))].sum(0) for a in strata], axis=0)
        dist.append(total[0] / total[1])
    return dict(blocks=sum(len(a) for a in strata), chains=len(strata), draws=2000, seed=40001,
                gain_interval95=np.quantile(dist, [.025, .975]).tolist(),
                gain_interval97_5=np.quantile(dist, [.0125, .9875]).tolist(),
                gate_interval='97.5% two-sided interval, adjusted for two fixed candidates per root protocol',
                limitation='Four historical TRAIN chains only; not a private-test uncertainty estimate')


def main():
    policy = json.loads((B / 'policy.json').read_text())
    assert policy['roles_allowed'] == ['TRAIN'] and policy['chains_allowed'] == [1, 6, 7, 10]
    df, coverage = build_role('TRAIN')
    assert sorted(df.chain.unique()) == [1, 6, 7, 10]
    df.to_csv(B / 'features_train.csv.gz', index=False)
    freeze = dict(policy_sha256=digest(B / 'policy.json'), feature_code_sha256=digest(B / 'features.py'),
                  root_protocol_sha256=digest(B.parent / 'protocol.json'),
                  solver_code_sha256=digest(B / 'logistic.py'), train_code_sha256=digest(__file__),
                  features_sha256=digest(B / 'features_train.csv.gz'),
                  v39_exact_features_sha256=digest(V39 / 'target_train_features.csv.gz'),
                  v39_oof_sha256=digest(V39 / 'target_train_oof.csv.gz'),
                  calendar_sha256=digest(W / policy['source_calendar']),
                  date_map_sha256=digest(W / policy['date_map']),
                  index_native_sha256={str(g): digest(V39 / ('index_g%d_native.csv' % g)) for g in range(1, 5)},
                  coverage=coverage, label_access_before_freeze=False)
    (B / 'freeze.json').write_text(json.dumps(freeze, indent=2))
    print('Features frozen before reading TRAIN reference labels', flush=True)

    # This saved file contains only the four permitted TRAIN chains.
    ref = pd.read_csv(V39 / 'target_train_oof.csv.gz')
    assert sorted(ref.chain.unique()) == [1, 6, 7, 10] and ref.role.eq('TRAIN').all()
    assert ref.ROW_ID.is_unique
    q = df[df.v39_eligible].merge(ref[['ROW_ID', 'target', 'oof_probability']], on='ROW_ID', validate='one_to_one')
    assert set(q.ROW_ID) == set(ref.ROW_ID) and len(q) == 92776
    q.rename(columns={'oof_probability': 'reference_probability'}, inplace=True)
    q = q.sort_values('ROW_ID').reset_index(drop=True)

    # Numerical parity: exact same six-feature model and OOF partitions as v39.
    v39_names = ['scaled_RET1', 'scaled_factor_next', 'group1', 'group2', 'group3', 'group4']
    ref_aligned = ref.set_index('ROW_ID').loc[q.ROW_ID]
    assert np.max(np.abs(q[v39_names].to_numpy(float) - ref_aligned[v39_names].to_numpy(float))) < 1e-11
    old_folds = json.loads((V39 / 'target_train_results.json').read_text())['folds']
    old_folds = {p['heldout_chain']: p for p in old_folds}
    parity = []
    y = (q.target.to_numpy() > 0).astype(int)
    old_x = q[v39_names].to_numpy(float)
    for held in [1, 6, 7, 10]:
        mask = q.chain.to_numpy() == held
        w, detail = fit_logistic(old_x[~mask], y[~mask])
        p = predict_proba(old_x[mask], w)
        prior = q.loc[mask, 'reference_probability'].to_numpy()
        record = dict(heldout_chain=held, coefficient_maxabs_delta=float(np.max(np.abs(w - old_folds[held]['coefficient']))),
                      probability_maxabs_delta=float(np.max(np.abs(p - prior))),
                      prediction_disagreements=int(((p > .5) != (prior > .5)).sum()), solver=detail)
        assert record['prediction_disagreements'] == 0 and record['probability_maxabs_delta'] < 1e-6
        parity.append(record)
    (B / 'numerical_parity.json').write_text(json.dumps(dict(passed=True, folds=parity), indent=2))
    print('Numerical v39 solver parity passed', flush=True)

    q['probability'] = q.reference_probability
    folds = []
    eligible = q.eligible.to_numpy(bool)
    x = q[FEATURE_NAMES].to_numpy(float)
    for held in [1, 6, 7, 10]:
        validation = (q.chain.to_numpy() == held) & eligible
        training = (q.chain.to_numpy() != held) & eligible
        w, details = fit_logistic(x[training], y[training])
        q.loc[validation, 'probability'] = predict_proba(x[validation], w)
        folds.append(dict(heldout_chain=held, train_rows=int(training.sum()), validation_rows=int(validation.sum()),
                          coefficients=w.tolist(), solver=details))
    result = dict(all=metrics(q), by_chain={str(k): metrics(a) for k, a in q.groupby('chain')},
                  by_group={str(k): metrics(a) for k, a in q.groupby('GROUP')},
                  covered_only=metrics(q[q.eligible]), bootstrap=bootstrap(q), folds=folds)
    positive_chains = sum(r['net'] > 0 for r in result['by_chain'].values())
    passed = result['all']['net'] > 0 and positive_chains >= 3 and result['bootstrap']['gain_interval97_5'][0] > 0
    result['gate'] = dict(passed=bool(passed), positive_chains=int(positive_chains), rule=policy['gate'],
                          dev_final_labels_accessed=False, no_public_score_used=True)
    q.drop(columns=['RET_%d' % k for k in range(1, 21)]).to_csv(B / 'oof_train.csv.gz', index=False)
    (B / 'results.json').write_text(json.dumps(result, indent=2))
    if passed:
        w, details = fit_logistic(x[eligible], y[eligible])
        model = dict(feature_names=FEATURE_NAMES, coefficients=w.tolist(), intercept=0, threshold=.5,
                     decision='probability strictly > 0.5, equivalently logit > 0',
                     train_rows=int(eligible.sum()), chains=[1, 6, 7, 10],
                     policy_sha256=freeze['policy_sha256'], features_sha256=freeze['features_sha256'],
                     frozen_before_dev_final_labels=True, solver=details)
        (B / 'frozen_model.json').write_text(json.dumps(model, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
