"""Independent checks on frozen prediction exports; does not open any Y file."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parent;B=O.parent;W=B.parent.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
model=json.loads((B/'target_frozen_model.json').read_text())
assert model['training_features_sha256']==sha(B/'target_train_features.csv.gz')
assert model['factor_returns_sha256']==sha(B/'market_returns.csv')
assert model['calendar_sha256']==sha(W/'work/v38_calendar/calendars_corrected_2025.npz')
train=pd.read_csv(B/'target_train_features.csv.gz')
m=np.load(W/'work/v32_validation/x_metadata.npz')
roles={};ids={}
for role in ['dev','final']:
 freeze=json.loads((O/(role+'_freeze.json')).read_text())
 for p,h in freeze['hashes'].items():assert sha(W/p)==h,p
 feat=pd.read_csv(O/(role+'_features.csv.gz')).set_index('ROW_ID')
 rows=pd.read_csv(O/(role+'_frozen_rows.csv.gz'))
 bank=json.loads((W/('work/v32_validation/'+role+'/all_pairs.json')).read_text())
 blocks=json.loads((W/('work/v38_calendar/hybrid_validation/'+role+'_blocks.json')).read_text())
 block={(b['k'],b['group']):b for b in blocks}
 base=np.load(W/('work/v38_calendar/hybrid_validation/'+role+'_predictions.npz'))['hybrid_ret1_outside']
 z=np.load(O/(role+'_frozen_predictions.npz'))
 assert np.array_equal(base,z['baseline'])
 ids[role]=set(rows.ROW_ID)
 assert not set(train.ROW_ID)&ids[role]
 admitted=rows[rows.eligible]
 scores=feat.loc[admitted.ROW_ID,model['feature_names']].to_numpy(float)@np.array(model['coefficients'])
 assert np.array_equal(scores>0,admitted.candidate.to_numpy(bool))
 assert np.array_equal(rows.candidate.to_numpy(bool),z['candidate'][rows.k,rows.allocation_index])
 assert np.array_equal(rows.ROW_ID,m['rid'][rows.source,rows.allocation_index])
 assert np.array_equal(rows.baseline.to_numpy(bool),base[rows.k,rows.allocation_index]>0)
 assert np.array_equal(rows.GROUP,m['G'][rows.allocation_index])
 expected=[]
 for r in rows.itertuples(index=False):
  bl=block[r.k,r.GROUP]
  yes=bl['selected_lag'] is not None and bl['selected_lag']>20 and m['M'][r.successor,r.allocation_index] and r.ROW_ID in feat.index
  expected.append(yes)
 assert np.array_equal(rows.eligible.to_numpy(bool),expected)
 unchanged=rows[~rows.eligible];assert (unchanged.baseline==unchanged.candidate).all()
 roles[role]=dict(all_rows=len(rows),eligible_rows=len(admitted),unchanged_outside_mask=len(unchanged),
    primary_rows=int(rows.primary.sum()),correct_identifiers=True,frozen_coefficients_reproduce_all_bits=True,
    mask_independently_reproduced=True,baseline_byte_equivalent=True,
    all_frozen_hashes_match=True)
assert not ids['dev']&ids['final']
report=dict(target_files_opened=False,training_features_hash_match=True,roles=roles,dev_final_row_ids_disjoint=True)
(O/'independent_freeze_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
