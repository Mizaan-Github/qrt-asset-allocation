"""Independent fixed test calendar audit. Reads X only; never labels/predictions.

Start/cadence/order are inherited hypotheses, not fitted by this script.
Strong overlap threshold 0.7 is inherited from previous X-only diagnostics.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

B=Path(__file__).resolve().parents[1]
O=Path(__file__).resolve().parent
cp=B/'calendars_corrected_2025.npz'
z=np.load(cp); dates=z['dates']; flags=z['open']; names=z['names']; C=flags.cumsum(0)
path=json.load(open('work/v32_forensics/v31_global_chronology.json'))['path']
assert len(path)==119 and 'DATE_2602' not in path
path.insert(path.index('DATE_2616')+1,'DATE_2602')
native_union=np.flatnonzero(flags.any(1))
start=np.where(dates[native_union]==np.datetime64('2016-01-04'))[0].item()
ix=native_union[start+21*np.arange(len(path))]; d=dates[ix]
assert len(set(path))==120
X=pd.read_csv('data/X_test_1zTtEnD.csv',
 usecols=['TS','GROUP','ALLOCATION','SIGNED_VOLUME_1']+['RET_%d'%k for k in range(1,21)])
assert set(path)==set(X.TS)
counts=X.groupby(['TS','GROUP']).size().unstack().reindex(path,columns=[1,2,3,4]).fillna(0).to_numpy(int)
sv=X.groupby(['TS','GROUP']).SIGNED_VOLUME_1.count().unstack().reindex(path,columns=[1,2,3,4]).fillna(0).to_numpy(int)
obs=counts>=20; pred=flags[ix]; pulses=((sv/np.maximum(counts,1)>.9)&obs).any(1)
wd=(d.astype('int64')+3)%7; p_pred=wd==0
date_rows=[dict(position=i,TS=path[i],calendar_date=str(d[i]),weekday=int(wd[i]),
 observed_presence=''.join(map(str,obs[i].astype(int))),
 predicted_presence=''.join(map(str,pred[i].astype(int))),
 sv1_pulse=bool(pulses[i]),predicted_sv1_pulse=bool(p_pred[i])) for i in range(120)]
pd.DataFrame(date_rows).to_csv(O/'test_date_map.csv',index=False)
lookup={p:j for p,j in zip(path,ix)}
group_rows=[]
for i,p in enumerate(path):
 for g in range(4):
  group_rows.append(dict(TS=p,calendar_date=str(d[i]),group=g+1,market=str(names[g]),rows=int(counts[i,g]),
   open=bool(pred[i,g]),sv1_finite=int(sv[i,g]),
   next_TS=path[i+1] if i<119 else None,
   native_sessions_to_next=int(C[ix[i+1],g]-C[ix[i],g]) if i<119 else None))
pd.DataFrame(group_rows).to_csv(O/'native_group_counts.csv',index=False)

E=json.load(open('work/v32_forensics/v31_overlap_evidence.json'))
reads=[]; strong=[]
for q in E:
 if q['mode']!='window': continue
 a,b,g=q['date'],q['successor'],q['group']; lag=int(C[lookup[b],g-1]-C[lookup[a],g-1])
 r=dict(TS=a,successor=b,source_date=str(dates[lookup[a]]),destination_date=str(dates[lookup[b]]),group=g,
  rows=q['rows'],v31_lag=q['lag'],calendar_lag=lag,
  v31_min_correlation=q['min_correlation'],lag_changed=lag!=q['lag'],out_of_window=not 1<=lag<=20)
 reads.append(r)
 if q['min_correlation'] is not None and q['min_correlation']>=.7:
  A=X[(X.TS==a)&(X.GROUP==g)].set_index('ALLOCATION'); D=X[(X.TS==b)&(X.GROUP==g)].set_index('ALLOCATION')
  alloc=A.index.intersection(D.index)
  cor=[]
  for k in range(1,21-q['lag']):
   u=A.loc[alloc,'RET_%d'%k].to_numpy(); v=D.loc[alloc,'RET_%d'%(k+q['lag'])].to_numpy()
   keep=np.isfinite(u)&np.isfinite(v)
   cor.append(float(np.corrcoef(u[keep],v[keep])[0,1]))
  strong.append(dict(**r,recomputed_raw_correlations=cor,stored_raw_correlations=q['raw_correlations'],
   raw_correlations_reproduced=bool(np.allclose(cor,q['raw_correlations'],atol=1e-6))))
pd.DataFrame(reads).to_csv(O/'v31_read_comparison.csv',index=False)
(O/'strong_overlap_audit.json').write_text(json.dumps(strong,indent=2))

old=np.load(B/'calendars_krx.npz'); old_dates=old['dates']; old_flags=old['open']
old_index=np.searchsorted(dates,old_dates); assert np.all(dates[old_index]==old_dates)
changes=[dict(date=str(old_dates[i]),market=str(names[g]),old_open=bool(old_flags[i,g]),new_open=bool(flags[old_index[i],g]),
 union_changed=bool(old_flags[i].any()!=flags[old_index[i]].any())) for i,g in zip(*np.where(old_flags!=flags[old_index]))]
(O/'calendar_changes_through_2024.json').write_text(json.dumps(changes,indent=2))

def diag(sl):
 o=obs[sl];p=pred[sl];u=pulses[sl];v=p_pred[sl]
 return dict(n=len(o),presence_cells=o.size,presence_errors=int((o!=p).sum()),
  closed_cells=int((~o).sum()),pulse_errors=int((u!=v).sum()),monday_pulses=int(u.sum()))
ambiguous=reads
summary=dict(target_data_read=False,prediction_or_public_score_read=False,
 calendar_file=str(cp),calendar_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),
 calendar_start=str(d[0]),calendar_end=str(d[-1]),
 policy=dict(start='2016-01-04',step_union_sessions=21,group_markets=list(map(str,names)),
  unmerge='DATE_2616 then DATE_2602',selected_prefix=59,strong_overlap_threshold=.7),
 validation_caveat='Calendar start selected on first 59 snapshots; split of DATE_2616/2602 was adaptive X-only diagnosis. No labels or leaderboard used.',
 whole=diag(slice(None)),prefix=diag(slice(0,59)),adaptive_suffix=diag(slice(59,None)),extension_2025=diag(d>=np.datetime64('2025-01-01')),
 mismatches=[r for r in date_rows if r['observed_presence']!=r['predicted_presence'] or r['sv1_pulse']!=r['predicted_sv1_pulse']],
 strong_overlap_blocks=len(strong),strong_overlap_calendar_matches=sum(not r['lag_changed'] for r in strong),
 strong_overlap_disagreements=[r for r in strong if r['lag_changed']],
 raw_correlations_all_reproduced=all(r['raw_correlations_reproduced'] for r in strong),
 native_lag_distribution={str(k):sum(r['rows'] for r in reads if r['calendar_lag']==k) for k in sorted({r['calendar_lag'] for r in reads})},
 changed_within_window_blocks=[r for r in reads if r['lag_changed'] and not r['out_of_window']],
 out_of_window_blocks=len([r for r in reads if r['out_of_window']]),out_of_window_rows=sum(r['rows'] for r in reads if r['out_of_window']),
 calendar_flag_changes_through_2024=changes)
(O/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps({k:v for k,v in summary.items() if k not in ['changed_within_window_blocks','calendar_flag_changes_through_2024']},indent=2))
