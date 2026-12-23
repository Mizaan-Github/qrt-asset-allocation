"""Release one frozen, verified candidate. Does not submit to platform."""
from pathlib import Path
import json,hashlib,csv,shutil
B=Path(__file__).resolve().parent;W=B.parent.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
dev=load(B/'validation/dev_metrics.json');final=load(B/'validation/final_metrics.json')
supp=load(B/'validation/supplementary_c9_metrics.json');audit=load(B/'independent_audit/candidate_audit.json')
train=load(B/'target_train_results.json');summary=load(B/'test_candidate/summary.json')
assert train['gate']['passed'] and dev['gate']['passed'] and final['gate']['passed']
assert supp['primary']['net']>0 and supp['known_outside']['net']>0
assert supp['known_outside_bootstrap']['interval95'][0]>0
assert audit['passed'] and audit['all_31870_bits_reproduced']
src=B/'test_candidate/candidate_v39.csv'
assert sha(src)==audit['candidate_sha256']==summary['candidate_sha256']
assert sha(B/'target_frozen_model.json')==audit['model_sha256']
for p in [B/'validation/dev_freeze.json',B/'validation/final_freeze.json',B/'validation/supplementary_c9_freeze.json']:
    for rel,h in load(p)['hashes'].items():assert sha(W/rel)==h,rel
out=W/'outputs/experimental/submission_qrt_v39_experimental.csv'
assert not out.exists() or sha(out)==sha(src),'Refuse overwrite of a different released candidate'
shutil.copyfile(src,out)
with out.open(newline='') as f:
    reader=csv.reader(f);assert next(reader)==['ROW_ID','prediction'];rows=list(reader)
assert len(rows)==31870 and len({r[0] for r in rows})==31870
assert all(r[1] in ['0','1'] for r in rows)
assert sha(out)==sha(src)
paths=[B/'target_train_policy.json',B/'target_frozen_model.json',B/'market_returns.csv',
 B/'test_candidate/policy.json',B/'test_candidate/summary.json',B/'independent_audit/candidate_audit.json',
 B/'validation/dev_metrics.json',B/'validation/final_metrics.json',B/'validation/supplementary_c9_metrics.json',
 W/'work/v38_calendar/calendars_corrected_2025.npz',W/'work/v38_calendar/final_calendar/test_date_map.csv']
controls=dict(version='v39_experimental',status='ready_for_user_submission',submitted_by_assistant=False,
 score_public=None,score_private=None,sha256=sha(out),rows=31870,changes_vs_v38=summary['changes'],
 positive_predictions=summary['positive'],replaced_rows=summary['covered_rows'],
 parameters_fixed_before_validation=True,public_score_optimized=False,
 actual_target_date_public_indices_used=True,not_a_live_forecasting_model=True,
 validation=dict(train_oof=train['all'],dev=dev['primary'],final_primary=final['primary'],
  supplementary=supp['primary'],supplementary_outside=supp['known_outside']),
 limitations=['Historical labels have prior research exposure; no pristine holdout claim.',
  'Changes validated in only three disjoint historical chains; short correlated time blocks.',
  'Validation dates2010–2015 versus test2016–2025; hidden private rank unknown.',
  'Known-successor validation does not test whole date/matching reconstruction end to end.',
  'External public realized target-session index returns used; no hidden challenge labels accessed.'],
 source_hashes={str(p.relative_to(W)):sha(p) for p in paths})
(W/'outputs/experimental/qrt_v39_experimental_controls.json').write_text(json.dumps(controls,indent=2)+'\n')
ledgerpath=W/'outputs/SCORES_QRT.json';ledger=load(ledgerpath)
entry=dict(version='v39_experimental',score_public=None,private_score=None,status='ready_for_user_submission; not_yet_scored',
 sha256=sha(out),changes_vs_v38=summary['changes'],positive_predictions=summary['positive'])
assert not any(r['version']=='v39_experimental' for r in ledger),'Already registered: preserve submission ledger'
ledger.append(entry);ledgerpath.write_text(json.dumps(ledger,indent=2)+'\n')
print(json.dumps(dict(file=str(out),sha256=sha(out),rows=len(rows),changes=summary['changes'],status=controls['status']),indent=2))
