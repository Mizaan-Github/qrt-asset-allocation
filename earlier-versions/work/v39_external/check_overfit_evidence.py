"""Read-only audit of frozen v39 evidence; writes report, never predictions."""
import csv,gzip,json,hashlib
from pathlib import Path
import numpy as np
B=Path(__file__).resolve().parent;W=B.parent.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def rows(p):
    op=gzip.open if str(p).endswith('.gz') else open
    with op(p,'rt',newline='') as f:return list(csv.DictReader(f))
controls=load(W/'outputs/experimental/qrt_v39_experimental_controls.json')
csv_path=W/'outputs/experimental/submission_qrt_v39_experimental.csv'
assert sha(csv_path)==controls['sha256']=='9ae0c7569f7f6f982901ced53a1ace2f7e781e48668371f1b50e78d943b981bf'
checks={p:sha(W/p)==h for p,h in controls['source_hashes'].items()}
for role in ['dev','final','supplementary_c9']:
    for p,h in load(B/f'validation/{role}_freeze.json')['hashes'].items():
        checks[p]=sha(W/p)==h
assert all(checks.values())
cal=np.load(W/'work/v38_calendar/calendars_corrected_2025.npz')
native={g:[str(d) for d in cal['dates'][cal['open'][:,g-1]]] for g in range(1,5)}
pos={g:{d:i for i,d in enumerate(v)} for g,v in native.items()}
data={'TRAIN':rows(B/'target_train_features.csv.gz'),
 'dev':rows(B/'validation/dev_features.csv.gz'),
 'final':rows(B/'validation/final_features.csv.gz'),
 'supplementary':rows(B/'validation/supplementary_c9_frozen_rows.csv.gz')}
ids={};sessions={};source_dates={};ranges={}
for name,rr in data.items():
    ids[name]={int(r['ROW_ID']) for r in rr};sessions[name]=set();source_dates[name]={r['calendar_date'] for r in rr}
    unique={(r['calendar_date'],int(r['GROUP'])) for r in rr}
    for day,g in unique:
        i=pos[g][day];assert i>=19 and i+1<len(native[g])
        sessions[name].update((g,d) for d in native[g][i-19:i+2])
    ranges[name]={'first_source':min(source_dates[name]),'last_source':max(source_dates[name]),
      'unique_source_dates':len(source_dates[name]),'rows':len(ids[name])}
overlaps={}
names=list(data)
for i,a in enumerate(names):
    for b in names[i+1:]:
        overlaps[a+':'+b]={'row_ids':len(ids[a]&ids[b]),'source_dates':len(source_dates[a]&source_dates[b]),
          'historic_or_next_session_market_dates':len(sessions[a]&sessions[b])}
assert all(not any(v.values()) for k,v in overlaps.items() if k.startswith('TRAIN:'))
grouped={}
for r in data['TRAIN']:grouped.setdefault(int(r['chain']),[]).append(r)
train_ranges={};train_windows={}
for chain,rr in grouped.items():
    ds={r['calendar_date'] for r in rr};train_ranges[str(chain)]={'first_source':min(ds),'last_source':max(ds),'rows':len(rr)}
    ss=set()
    for day,g in {(r['calendar_date'],int(r['GROUP'])) for r in rr}:
        i=pos[g][day];ss.update((g,d) for d in native[g][i-19:i+2])
    train_windows[chain]=ss
train_overlap={f'{a}:{b}':len(train_windows[a]&train_windows[b]) for a in train_windows for b in train_windows if a<b}
assert not any(train_overlap.values())
dev=load(B/'validation/dev_metrics.json');final=load(B/'validation/final_metrics.json');supp=load(B/'validation/supplementary_c9_metrics.json')
# Post-submission sensitivity audit only: remove supplementary rows sharing any
# historical/target-market session with DEV. Never use this filter for prediction.
shared=sorted(sessions['dev']&sessions['supplementary'])
supp_eval=rows(B/'validation/supplementary_c9_evaluated_rows.csv.gz')
kept=[];removed=[]
for r in supp_eval:
    g=int(r['GROUP']);i=pos[g][r['calendar_date']]
    used={(g,d) for d in native[g][i-19:i+2]}
    (removed if used&sessions['dev'] else kept).append(r)
def score(rr):
    diffs=[];wins=losses=0
    for r in rr:
        y=r['truth'].lower()=='true';bc=(int(r['baseline'])==y);pc=(int(r['candidate'])==y)
        diffs.append(int(pc)-int(bc));wins+=int(pc and not bc);losses+=int(bc and not pc)
    return {'rows':len(rr),'net':sum(diffs),'wins':wins,'losses':losses,'gain':sum(diffs)/len(rr) if rr else None}
sensitivity={'fixed_rule':'Remove every supplementary row whose20historical or target index session intersects the DEV feature-session set. Audit only, no CSV/model change.',
 'shared_group_dates':shared,'excluded':score(removed),'retained_all':score(kept),
 'retained_known_outside':score([r for r in kept if r['known_outside'].lower()=='true'])}
report={'fresh_target_files_read':False,'previously_evaluated_targets_read_for_sensitivity_only':True,'model_or_prediction_changes':False,'verified_frozen_artifacts':len(checks),
 'all_frozen_hashes_match':True,'submission_sha256':sha(csv_path),'ranges':ranges,'training_chain_ranges':train_ranges,
 'pairwise_overlaps':overlaps,'leave_one_train_chain_out_window_overlap':train_overlap,'supplementary_overlap_sensitivity':sensitivity,
 'heldout_replacement_effects':{'dev':dev['eligible'],'final':final['eligible'],'supplementary':supp['known_outside']},
 'public_score_as_reported':.7173517414496392,'gain_vs_v38':.7173517414496392-.700596171948541,
 'interpretation':['No admitted TRAIN/validation row, source date, or historic/next-session market date overlap detected.',
 'DEV and supplementary validation share five group/session historical dates; no shared ROW_ID/source dates. Supplementary sensitivity exclusion reported separately; original metrics retained.',
 'All saved frozen model/policy/validation signatures and delivered prediction checksum still match.',
 'These checks establish artifact consistency, not a cryptographic proof of the historical time each choice was made.',
 'The full pipeline inherits earlier label-informed research and public feedback; zero overfit cannot be established.',
 'Validation has previously exposed labels, only three affected historical periods, and known successors.',
 'Public score alone and its absolute level cannot certify private generalization.',
 'Features include realized external market returns on target date; retrospective reconstruction, not live forecasting.']}
(B/'post_submission_audit_2026_10_17.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ['verified_frozen_artifacts','pairwise_overlaps','supplementary_overlap_sensitivity','gain_vs_v38']},indent=2))
