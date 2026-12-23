"""Separate scalar implementation from raw X and raw public close responses.

No predictor imports, no target reads, no leaderboard-driven selection.
This is a second implementation checked by root, not an independent holdout.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv,json,math,hashlib,datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np

B=Path(__file__).resolve().parent; W=B.parent.parent
O=B/'independent_audit'; O.mkdir(exist_ok=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_csv(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def finite(v):return v is not None and math.isfinite(v)

model=json.loads((B/'target_frozen_model.json').read_text())
assert model['threshold']==.5 and model['intercept']==0
assert model['feature_names']==['scaled_RET1','scaled_factor_next','group1','group2','group3','group4']
calpath=W/'work/v38_calendar/calendars_corrected_2025.npz'
assert sha(calpath)==model['calendar_sha256']
assert sha(B/'market_returns.csv')==model['factor_returns_sha256']
cal=np.load(calpath)
sessions={g:[str(d) for d in cal['dates'][cal['open'][:,g-1]]] for g in range(1,5)}
session_pos={g:{d:i for i,d in enumerate(ds)} for g,ds in sessions.items()}
market={r['date']:r for r in read_csv(B/'market_returns.csv')}
returns={};price_audit=[]
manifest=json.loads((B/'data_manifest.json').read_text())
for g in range(1,5):
    path=B/f'index_g{g}_raw.json';assert sha(path)==manifest['indices'][g-1]['raw_sha256']
    q=json.loads(path.read_text())['chart']['result'][0]
    tz=ZoneInfo(q['meta']['exchangeTimezoneName'])
    prices={datetime.datetime.fromtimestamp(ts,tz).date().isoformat():p for ts,p in zip(q['timestamp'],q['indicators']['quote'][0]['close'])}
    rr={};errors=[];checked=0
    for i,d in enumerate(sessions[g]):
        p=prices.get(d);previous=prices.get(sessions[g][i-1]) if i else None
        val=p/previous-1 if finite(p) and finite(previous) and previous!=0 else None
        rr[d]=val
        if d not in market:continue
        saved=market[d][f'g{g}'];saved=float(saved) if saved else None
        assert finite(saved)==finite(val),(g,d,saved,val)
        if finite(val):
            errors.append(abs(saved-val));assert abs(saved-val)<1e-14
        checked+=1
    returns[g]=rr
    price_audit.append(dict(group=g,sessions_checked=checked,max_return_difference=max(errors)))

raw=read_csv('data/X_test_1zTtEnD.csv')
sample=read_csv('data/sample_submission_SpGVFuH.csv')
baseline_path=W/'outputs/experimental/submission_qrt_v38_experimental.csv'
assert sha(baseline_path)=='d1ec0a966133f37189203a2c9fb0b6678d84ea8503d61e1d4e002cf639f9da17'
base_rows=read_csv(baseline_path)
candidate_path=B/'test_candidate/candidate_v39.csv';candidate=read_csv(candidate_path)
assert len(raw)==len(sample)==len(base_rows)==len(candidate)==31870
assert list(candidate[0])==['ROW_ID','prediction']
ids=[int(r['ROW_ID']) for r in raw]
assert len(set(ids))==31870
assert ids==[int(r['ROW_ID']) for r in sample]==[int(r['ROW_ID']) for r in base_rows]==[int(r['ROW_ID']) for r in candidate]
assert set(r['prediction'] for r in candidate)<={'0','1'}
base={int(r['ROW_ID']):int(r['prediction']) for r in base_rows};expected=base.copy()
actual={int(r['ROW_ID']):int(r['prediction']) for r in candidate}
details={int(r['ROW_ID']):r for r in read_csv(B/'test_candidate/predictions.csv.gz')} if False else {}
import gzip
with gzip.open(B/'test_candidate/predictions.csv.gz','rt',newline='') as f:details={int(r['ROW_ID']):r for r in csv.DictReader(f)}
date_map={r['TS']:r['calendar_date'] for r in read_csv(W/'work/v38_calendar/final_calendar/test_date_map.csv')}
blocks=json.loads((W/'work/v38_calendar/candidate/blocks.json').read_text())
outside={(b['date'],b['group']):b for b in blocks if b['action']=='outside_source_RET1'}
available={(r['TS'],r['ALLOCATION']) for r in raw}
counts={};allowed=set();covered=set();changes=[];logit_errors=[];margin=[]
for row in raw:
    rid=int(row['ROW_ID']);g=int(row['GROUP']);b=outside.get((row['TS'],g))
    if b is None or (b['successor'],row['ALLOCATION']) not in available:continue
    allowed.add(rid);key=(row['TS'],g);counts[key]=counts.get(key,0)+1
    values=[float(row[f'RET_{k}']) if row[f'RET_{k}'] else float('nan') for k in range(1,21)]
    assert base[rid]==int(values[0]>0)
    i=session_pos[g][date_map[row['TS']]];assert i>=19 and i+1<len(sessions[g])
    factors=[returns[g][sessions[g][i-k]] for k in range(20)]
    target_date=sessions[g][i+1];next_factor=returns[g][target_date]
    if not all(map(finite,values+factors+[next_factor])):continue
    mean=math.fsum(values)/20;sd=math.sqrt(math.fsum((v-mean)**2 for v in values)/20)
    denom=math.fsum(v*v for v in factors)
    if sd==0 or denom==0:continue
    beta=math.fsum(a*b for a,b in zip(values,factors))/denom
    clip=lambda v:min(5,max(-5,v))
    feat=[clip(values[0]/sd),clip(beta*next_factor/sd)]+[int(g==k) for k in range(1,5)]
    logit=math.fsum(a*b for a,b in zip(feat,model['coefficients']))
    bit=int(logit>0);expected[rid]=bit;covered.add(rid);margin.append(abs(logit))
    assert rid in details
    saved=details[rid];assert saved['target_calendar_date']==target_date
    err=abs(logit-float(saved['logit']));assert err<1e-11
    logit_errors.append(err)
    assert bit==int(saved['new']) and base[rid]==int(saved['old'])
    if bit!=base[rid]:changes.append(rid)
assert set(details)==covered
assert len(allowed)==sum(b['common_rows'] for b in outside.values())==12046
assert all(counts[k]==b['common_rows'] for k,b in outside.items())
assert expected==actual
assert all(actual[r]==base[r] for r in set(ids)-covered)
result=dict(passed=True,rows=31870,correct_columns=True,unique_ordered_ids_match_sample=True,binary_only=True,
 raw_public_returns_reconstructed=price_audit,allowed_rows=len(allowed),complete_rows=len(covered),
 missing_factor_or_input_rows_preserved=len(allowed-covered),changes=len(changes),positive=sum(actual.values()),
 all_31870_bits_reproduced=True,max_logit_difference=max(logit_errors),minimum_absolute_logit=min(margin),
 implementation='Scalar math.fsum calculations from raw X_test and raw public index close JSON; no predictor imports; no targets read. Root executed a second implementation; separate agent stopped after checking mask count.',
 candidate_sha256=sha(candidate_path),model_sha256=sha(B/'target_frozen_model.json'),script_sha256=sha(__file__))
(O/'candidate_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
