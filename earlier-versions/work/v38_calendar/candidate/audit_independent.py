"""Independent raw-X reproduction of frozen v38, without importing exporter."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
DOWNLOADS = Path('data')
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

xp = DOWNLOADS/'X_test_1zTtEnD.csv'
x = pd.read_csv(xp)
s = pd.read_csv(DOWNLOADS/'sample_submission_SpGVFuH.csv')
bpath = ROOT/'outputs/experimental/submission_qrt_v36_experimental.csv'
base = pd.read_csv(bpath)
candidate_path = OUT/'candidate_v38.csv'
candidate = pd.read_csv(candidate_path)
assert len(x) == len(s) == len(base) == len(candidate) == 31870
assert candidate.columns.tolist() == ['ROW_ID', 'prediction']
assert not candidate.isna().any().any()
assert candidate.ROW_ID.is_unique and set(candidate.prediction).issubset({0,1})
assert all(np.array_equal(candidate.ROW_ID, frame.ROW_ID) for frame in (x, s, base))
assert digest(bpath) == '416119e4ffc81b3ed4e35d81f4d3827c0ccb4eda035e2b84876b8482d0a8fbf6'
assert x.groupby('ALLOCATION').GROUP.nunique().max() == 1

retcols = ['RET_'+str(i) for i in range(1,21)]
scale_path = ROOT/'work/v38_calendar/hybrid_validation/train_scale.npz'
trained = np.load(scale_path)
train_sd = dict(zip(trained['alloc'].tolist(), trained['sd']))
test_sd = {a: np.nanstd(frame[retcols].to_numpy().ravel())
           for a, frame in x.groupby('ALLOCATION', sort=True)}
frames = {name: f.set_index('ALLOCATION').sort_index()
          for name, f in x.groupby('TS')}
cal_path = ROOT/'work/v38_calendar/calendars_corrected_2025.npz'
cal = np.load(cal_path)
map_path = ROOT/'work/v38_calendar/final_calendar/test_date_map.csv'
mapping = pd.read_csv(map_path)
dates = {row.TS: np.datetime64(row.calendar_date, 'D')
         for row in mapping.itertuples()}
assert len(dates) == 120 and set(dates) == set(x.TS)
rules_path = ROOT/'work/v32_forensics/v31_frozen_rules.json'
rules = json.loads(rules_path.read_text())
assert len({(r['date'],r['group']) for r in rules}) == len(rules)
recomputed = dict(zip(base.ROW_ID, base.prediction))
base_by_id = recomputed.copy()
priority_ids, fallback_ids, missing_ids = set(), set(), set()
blocks = []
for rule in rules:
    source = frames[rule['date']]
    source = source.loc[source.GROUP == rule['group']]
    if rule['mode'] != 'window':
        fallback_ids.update(source.ROW_ID.astype(int))
        continue
    destination = frames[rule['successor']]
    common = sorted(set(source.index).intersection(destination.index))
    missing_ids.update(source.loc[~source.index.isin(common)].ROW_ID.astype(int))
    source = source.loc[common]
    destination = destination.loc[common]
    u_raw = source[retcols].to_numpy()
    v_raw = destination[retcols].to_numpy()
    scales = np.array([test_sd[a] for a in common])
    u_norm, v_norm = u_raw/(scales[:,None]+1e-15), v_raw/(scales[:,None]+1e-15)
    empirical = []
    old_lag = rule['lag']
    if 13 <= old_lag <= 19:
        for column in range(20-old_lag):
            a, b = u_norm[:,column], v_norm[:,column+old_lag]
            valid = np.isfinite(a) & np.isfinite(b)
            empirical.append(float(np.corrcoef(a[valid], b[valid])[0,1])
                             if valid.sum() >= 20 else float('nan'))
    strong = bool(empirical) and all(np.isfinite(c) and c > .7 for c in empirical)
    eligible_days = ((cal['dates'] > dates[rule['date']]) &
                     (cal['dates'] <= dates[rule['successor']]))
    lag = int(cal['open'][eligible_days, rule['group']-1].sum())
    assert lag > 0
    record = dict(source=rule['date'], destination=rule['successor'], group=rule['group'],
                  v31_lag=old_lag, calendar_lag=lag, common_rows=len(common),
                  min_empirical_corr=min(empirical) if empirical else None)
    if strong:
        priority_ids.update(source.ROW_ID.astype(int))
        record['action'] = 'preserve_observed_overlap'
        values = None
    elif lag > 20:
        values = u_raw[:,0]
        record['action'] = 'outside_source_RET1'
    else:
        record['action'] = 'calendar_read'
        values = v_raw[:,lag-1]
        if 13 <= lag <= 19:
            scales = np.array([train_sd[a] for a in common], dtype=np.float32)
            u = (u_raw.astype(np.float32)/scales[:,None]).astype(np.float64)
            v = (v_raw.astype(np.float32)/scales[:,None]).astype(np.float64)
            if not (np.isfinite(u).all() and np.isfinite(v).all()):
                values = None
                record['action'] = 'nonfinite_transport_preserved'
            else:
                # Augmented least squares independently reproduces ridge n*I.
                shared = 20-lag
                features = v[:,lag:]
                target = v[:,lag-1]
                design = np.vstack([features, np.sqrt(len(common))*np.eye(shared)])
                response = np.r_[target, np.zeros(shared)]
                coefficients = np.linalg.lstsq(design, response, rcond=None)[0]
                values = target + (u[:,:shared]-features)@coefficients
    if values is not None:
        for row_id, value in zip(source.ROW_ID.astype(int), values):
            if np.isfinite(value):
                recomputed[row_id] = int(value > 0)
    record['changes'] = sum(recomputed[int(i)] != base_by_id[int(i)] for i in source.ROW_ID)
    blocks.append(record)

expected = np.array([recomputed[int(i)] for i in candidate.ROW_ID])
differences = np.flatnonzero(expected != candidate.prediction.to_numpy())
assert len(differences) == 0, f'{len(differences)} reproduction mismatches'
for preserved in (priority_ids, fallback_ids, missing_ids):
    assert all(recomputed[i] == base_by_id[i] for i in preserved)
changed = candidate.prediction.to_numpy() != base.prediction.to_numpy()
weak = [r for r in blocks if r['group'] == 2 and r['source'] in ['DATE_2582','DATE_2598']]
summary = dict(
    result='PASS — all 31870 predictions independently reproduced from raw X_test',
    rows=31870, exact_prediction_matches=int((expected == candidate.prediction).sum()),
    reproduction_mismatches=0, changes_from_v36=int(changed.sum()),
    positive_predictions=int(candidate.prediction.sum()),
    row_id_order_matches_raw_test_sample_and_base=True,
    unique_ids=True, binary=True, no_missing_values=True,
    preserved_observed_overlap_rows=len(priority_ids),
    preserved_non_window_mode_rows=len(fallback_ids),
    preserved_missing_destination_allocation_rows=len(missing_ids),
    action_counts={action:dict(blocks=sum(r['action']==action for r in blocks),
                              changes=sum(r['changes'] for r in blocks if r['action']==action))
                   for action in sorted({r['action'] for r in blocks})},
    known_weak_hong_kong_blocks=weak,
    limitations=[
        'Implementation audit only; does not establish gain on hidden test labels.',
        'Two Hong Kong calendar reads have weak return-overlap evidence and remain included by frozen policy.',
        'Calendar alignment involved adaptive X-only corrections; no claim of pristine calendar validation.',
        'Only two confirmed historical chains underpin the calendar reader evaluation; candidate remains experimental.'
    ],
    target_data_read=False, exporter_imported=False, cached_test_panels_read=False,
    inputs_sha256={str(p):digest(p) for p in [xp,bpath,candidate_path,scale_path,cal_path,map_path,rules_path]})
(OUT/'independent_audit.json').write_text(json.dumps(summary, indent=2)+'\n')
(OUT/'independent_audit.md').write_text('''# Audit indépendant du candidat v38

**PASS : les 31 870 prédictions sont reproduites exactement depuis le CSV X_test brut.**

L’audit ne charge ni le code exporteur, ni son tableau X en cache, ni les cibles. Le calcul des séances compte directement les jours ouverts ; le transport est recalculé par moindres carrés augmentés, indépendamment du solveur de l’exporteur.

Format conforme : colonnes ROW_ID,prediction, 31 870 identifiants uniques dans l’ordre exact de X_test, de l’exemple et de la v36 ; uniquement 0 et 1, sans valeur manquante. Le fichier comporte 6 349 différences avec la v36 et 16 194 prédictions positives. Les chevauchements empiriques prioritaires, les modes de repli et les allocations absentes chez le successeur sont préservés.

Le contrôle confirme l’implémentation, pas le score futur. Deux lectures hongkongaises restent incertaines : DATE_2582 → DATE_2579 et DATE_2598 → DATE_2567. Leur chevauchement de rendements est faible ; elles sont conservées conformément à la politique figée, sans retouche après validation. La validation historique porte sur seulement deux chaînes calendaires confirmées : **livraison expérimentale uniquement**.
''')
print(json.dumps(summary, indent=2))
