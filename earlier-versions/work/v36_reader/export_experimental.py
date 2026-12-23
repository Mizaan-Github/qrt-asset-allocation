"""Export frozen X-only overlap transport on v31 decisions, experimental only.

No target file is read, no leaderboard score is used to select predictions.
Requires fixed lambda=1/mix=1 policy and preserves every other v31 decision.
"""
import os, json, csv, hashlib
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np

OUT=Path('outputs/experimental'); OUT.mkdir(exist_ok=True)
DOWNLOADS=Path('data')
BASE=Path('outputs/reference/submission_qrt_v31_claude.csv')
RULES=Path('work/v32_forensics/v31_frozen_rules.json')
POLICY=Path('work/v36_reader/policy.json')
PART=Path('work/v32_validation/partitions.json')
META=Path('work/v32_validation/x_metadata.npz')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(BASE)=='10214617380fd792a5bef0ef26efb70c76951217b370c9cac70752e55e795b8a'
policy=json.load(open(POLICY)); assert policy['regularization']==policy['mix']==1.0
# TRAIN-role dates are explicitly fixed. X-only metadata gives chain labels
# through pre-existing refined chronology; target column is never loaded.
import pickle
chains=pickle.load(open('work/v25/refined.pkl','rb'))['chains']
trroles=json.load(open(PART))['partitions']['train']
trdates={f'DATE_{int(d):04d}' for ci in trroles for d in chains[ci]}
meta=np.load(META); allocations=list(meta['allocations']); ax={str(a):k for k,a in enumerate(allocations)}
values=[[] for _ in allocations]
with (DOWNLOADS/'X_train_9xQjqvZ.csv').open() as f:
    for row in csv.DictReader(f):
        if row['TS'] in trdates and row['RET_1']:
            values[ax[row['ALLOCATION']]].append(float(row['RET_1']))
# Match original panel float32 normalization and independently check precision.
sd=np.array([np.std(np.array(v,dtype=np.float32)) for v in values],dtype=np.float32)
sd64=np.array([np.std(np.array(v,dtype=float)) for v in values])
assert np.isfinite(sd).all() and (sd>0).all()
with (DOWNLOADS/'X_test_1zTtEnD.csv').open() as f: test=list(csv.DictReader(f))
lookup={(r['TS'],r['ALLOCATION']):r for r in test}
rules=json.load(open(RULES))
rows_by_block={}
for r in test: rows_by_block.setdefault((r['TS'],int(r['GROUP'])),[]).append(r)
with BASE.open() as f: base=list(csv.DictReader(f))
pred={int(r['ROW_ID']):int(r['prediction']) for r in base}
original=pred.copy(); changes=[]; blocks=[]; allowed=set(); precision_disagreements=0

def ret(row): return np.array([float(row[f'RET_{k}']) if row[f'RET_{k}'] else np.nan for k in range(1,21)])

for rule in rules:
    if rule['mode']!='window' or not 13<=rule['lag']<=19: continue
    L=rule['lag']; group=rule['group']; src=rule['date']; dst=rule['successor']
    rr=sorted([r for r in rows_by_block[src,group] if (dst,r['ALLOCATION']) in lookup],key=lambda r:ax[r['ALLOCATION']])
    if len(rr)<20: continue
    idx=np.array([ax[r['ALLOCATION']] for r in rr])
    uraw=np.array([ret(r) for r in rr]); vraw=np.array([ret(lookup[dst,r['ALLOCATION']]) for r in rr])
    if not (np.isfinite(uraw).all() and np.isfinite(vraw).all()):
        blocks.append(dict(date=src,group=group,lag=L,status='nonfinite_inputs_preserved')); continue
    u=(uraw.astype(np.float32)/sd[idx,None]).astype(float)
    v=(vraw.astype(np.float32)/sd[idx,None]).astype(float)
    U=u[:,:20-L]; V=v[:,L:]; r=v[:,L-1]
    p=r+(U-V)@np.linalg.solve(V.T@V+len(rr)*np.eye(20-L),V.T@r)
    # Independent precision check with direct raw CSV float64 inputs.
    u64=uraw/sd64[idx,None]; v64=vraw/sd64[idx,None]
    V64=v64[:,L:]; r64=v64[:,L-1]
    p64=r64+(u64[:,:20-L]-V64)@np.linalg.solve(V64.T@V64+len(rr)*np.eye(20-L),V64.T@r64)
    precision_disagreements+=int(((p>0)!=(p64>0)).sum())
    assert np.isfinite(p).all()
    nchange=0
    for k,row in enumerate(rr):
        rid=int(row['ROW_ID']); allowed.add(rid)
        assert original[rid]==int(r[k]>0), (src,group,rid,'Reference mismatch')
        pred[rid]=int(p[k]>0)
        if pred[rid]!=original[rid]:
            nchange+=1
            changes.append(dict(row_id=rid,date=src,group=group,successor=dst,lag=L,
                                old=original[rid],new=pred[rid],base_margin=float(r[k]),new_margin=float(p[k])))
    blocks.append(dict(date=src,group=group,lag=L,rows=len(rr),changed=nchange,status='finite'))
assert precision_disagreements==0
assert all(pred[r]==original[r] for r in pred if r not in allowed)
with (DOWNLOADS/'sample_submission_SpGVFuH.csv').open() as f: sample=list(csv.DictReader(f))
assert [int(r['ROW_ID']) for r in base]==[int(r['ROW_ID']) for r in sample]
assert len(base)==len(pred)==31870
path=OUT/'submission_qrt_v36_experimental.csv'
assert not path.exists(), 'Never overwrite an existing submission.'
with path.open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['ROW_ID','prediction'])
    w.writerows((r['ROW_ID'],pred[int(r['ROW_ID'])]) for r in base)
control=dict(status='EXPERIMENTAL ONLY: promotion criteria not all satisfied; public/private gain unverified',
             rows=len(base),changed=len(changes),unchanged=len(base)-len(changes),eligible_rows=len(allowed),
             positive_predictions=sum(pred.values()),precision_disagreements=precision_disagreements,
             sha256=sha(path),base_sha256=sha(BASE),rules_sha256=sha(RULES),policy_sha256=sha(POLICY),
             policy=policy,clarification='The transport is X-only; inherited legacy lag models were supervised on TRAIN. v31 successors and lags are preserved.',
             scope='Only v31 window reads with lag13..19 and complete source/destination returns; all groups; fixed lambda1; all other v31 predictions unchanged.',
             development=json.load(open('work/v36_reader/dev_metrics.json')),
             replication=json.load(open('work/v36_reader/replication/metrics.json')),
             score_public=None,score_private=None,submitted=False,
             no_public_score_row_selection=True,
             limitations=['Historical validation exposure','Known successors in validation; no end-to-end reconstruction comparison',
                          'Gain small; bootstrap intervals include zero','v31 remains the reference until evidence supports replacement'])
(OUT/'qrt_v36_experimental_controls.json').write_text(json.dumps(control,indent=2)+'\n')
(OUT/'qrt_v36_experimental_changes.json').write_text(json.dumps(changes,indent=2)+'\n')
(OUT/'qrt_v36_experimental_blocks.json').write_text(json.dumps(blocks,indent=2)+'\n')
print(json.dumps({k:control[k] for k in ['status','rows','changed','unchanged','eligible_rows','positive_predictions','sha256','precision_disagreements']},indent=2))
