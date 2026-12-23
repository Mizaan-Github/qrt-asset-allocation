"""Freeze external-factor validation predictions without Y, then gated role evaluation.

prepare may be run before authorization. evaluate requires authorization.json written
by root and checks all frozen inputs before interpreting permitted label values.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import sys, json, hashlib, csv, pickle, argparse
from pathlib import Path
import numpy as np
import pandas as pd

O=Path(__file__).resolve().parent
B=O.parent
W=B.parent.parent
sys.path.insert(0,str(B))
from target_features import build_features, FEATURE_NAMES

EXPECTED={'dev':62368,'final':91604}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj): Path(p).write_text(json.dumps(obj,indent=2)+'\n')

def policy():
    return dict(model='Exactly the six fixed TRAIN-fitted logistic coefficients; threshold linear score>0.',
      mask='Only v38 selected_lag>20 blocks, source and successor allocation both present, independently calendar-confirmed source, and finite complete one-factor features. All other predictions unchanged.',
      baseline='work/v38_calendar/hybrid_validation/{role}_predictions.npz:hybrid_ret1_outside',
      primary='All source rows in bank marked primary: DEV62368, FINAL91604. No masking by target values or correctness.',
      reporting='Eligible rows, changes, wins/losses, per date/group/chain/component, finite coverage, all-row gain.',
      bootstrap=dict(unit='20 reconstructed union-session blocks within each historical chain; all source rows retained',draws=10000,seed=39039,stratified_by='chain'),
      gate_dev='Primary correct-count net>0 and eligible-mask paired block-bootstrap95 lower bound>0. Final evaluation requires separate root authorization.',
      limitation='Only one independently mapped DEV chain (8) and one mapped FINAL chain (0); DEV significance alone does not establish multiple-regime robustness. All historical periods have previous research exposure.',
      no_test_predictions=True,labels_require_explicit_authorization=True)

def prepare_features(role):
    df,coverage=build_features(role)
    df.to_csv(O/(role+'_features.csv.gz'),index=False)
    q=dict(role=role,rows=len(df),dates=int(df.TS.nunique()),chains=sorted(map(int,df.chain.unique())),coverage=coverage,
      feature_names=FEATURE_NAMES,features_sha256=sha(O/(role+'_features.csv.gz')),
      script_sha256=sha(B/'target_features.py'),calendar_sha256=sha(W/'work/v38_calendar/calendars_corrected_2025.npz'),
      factor_sha256=sha(B/'market_returns.csv'),map_sha256=sha(W/'work/v38_calendar/factor_date_map.csv'),targets_accessed=False)
    write(O/(role+'_features_freeze.json'),q)
    print(role,'features',q['rows'],q['dates'],flush=True)

def prepare(role):
    if not (O/(role+'_features.csv.gz')).exists():prepare_features(role)
    df=pd.read_csv(O/(role+'_features.csv.gz'))
    ff=json.loads((O/(role+'_features_freeze.json')).read_text())
    for key,p in [('features_sha256',O/(role+'_features.csv.gz')),('script_sha256',B/'target_features.py'),
                  ('calendar_sha256',W/'work/v38_calendar/calendars_corrected_2025.npz'),('factor_sha256',B/'market_returns.csv'),
                  ('map_sha256',W/'work/v38_calendar/factor_date_map.csv')]: assert ff[key]==sha(p),(key,'changed')
    model=json.loads((B/'target_frozen_model.json').read_text())
    train_result=json.loads((B/'target_train_results.json').read_text())
    assert train_result['gate']['passed']
    assert model['feature_names']==FEATURE_NAMES and len(model['coefficients'])==6
    assert model['intercept']==0 and model['threshold']==.5 and model['frozen_before_dev_final_labels']
    assert model['factor_returns_sha256']==ff['factor_sha256'] and model['calendar_sha256']==ff['calendar_sha256']
    assert model['policy_sha256']==sha(B/'target_train_policy.json')
    assert ff['chains']==({'dev':[8],'final':[0]}[role])
    train=pd.read_csv(B/'target_train_features.csv.gz',usecols=['ROW_ID','TS','chain'])
    assert not set(train.ROW_ID)&set(df.ROW_ID) and not set(train.TS)&set(df.TS) and not set(train.chain)&set(df.chain)
    meta=np.load(W/'work/v32_validation/x_metadata.npz');M=meta['M'];RID=meta['rid'];G=meta['G']
    masks=np.load(W/'work/v33_fallback_validation/validation_masks.npz')
    train_comps=set(masks['component_id'][np.isin(masks['row_id'],train.ROW_ID)])
    eval_comps=set(masks['component_id'][np.isin(masks['row_id'],df.ROW_ID)])
    assert not train_comps&eval_comps
    bank=json.loads((W/('work/v32_validation/'+role+'/all_pairs.json')).read_text())
    blocks=json.loads((W/('work/v38_calendar/hybrid_validation/'+role+'_blocks.json')).read_text())
    block_by={(b['k'],b['group']):b for b in blocks}
    base=np.load(W/('work/v38_calendar/hybrid_validation/'+role+'_predictions.npz'))['hybrid_ret1_outside']
    assert base.shape==(len(bank),278) and np.isfinite(base).all()
    prediction=(base>0).copy();eligible=np.zeros_like(prediction);mask_outside=np.zeros_like(prediction)
    feats=df.set_index('ROW_ID');coef=np.asarray(model['coefficients'],float)
    chains=pickle.load(open(W/'work/v25/refined.pkl','rb'))['chains']
    positions={(ci,int(d)-1):j for ci,c in enumerate(chains) for j,d in enumerate(c)}
    records=[]
    for k,entry in enumerate(bank):
        i,j,ci=entry['source'],entry['successor'],entry['chain']
        assert i!=j and i<2522 and j<2522
        for ai in np.flatnonzero(M[i]):
            g=int(G[ai]);bl=block_by[k,g];rid=int(RID[i,ai]);assert rid>=0
            assert bl['source']==i and bl['successor']==j and bl['chain']==ci
            outside=bool(bl['selected_lag'] is not None and bl['selected_lag']>20 and M[j,ai])
            mask_outside[k,ai]=outside
            admitted=outside and rid in feats.index
            linear=None;date=None;target_date=None
            if admitted:
                f=feats.loc[rid]
                assert f.TS=='DATE_%04d'%(i+1) and int(f.GROUP)==g and int(f.chain)==ci
                assert bool(base[k,ai]>0)==bool(f.ret1>0),'Baseline not source RET1'
                linear=float(np.dot(f[FEATURE_NAMES].to_numpy(dtype=float),coef))
                assert np.isfinite(linear)
                prediction[k,ai]=linear>0;eligible[k,ai]=True
                date=f.calendar_date;target_date=f.target_calendar_date
            records.append(dict(k=k,allocation_index=int(ai),ROW_ID=rid,source=i,successor=j,TS='DATE_%04d'%(i+1),
              GROUP=g,chain=ci,component=bl['component'],primary=bool(bl['primary']),dense=bool(bl['dense']),
              temporal_block=positions[ci,i]//20,calendar_date=date,target_calendar_date=target_date,
              selected_lag=bl['selected_lag'],outside=outside,eligible=admitted,baseline=int(base[k,ai]>0),
              candidate=int(prediction[k,ai]),linear_score=linear))
    rr=pd.DataFrame(records);assert rr.ROW_ID.is_unique and rr.primary.sum()==EXPECTED[role]
    assert np.array_equal(prediction[~eligible],(base>0)[~eligible])
    rr.to_csv(O/(role+'_frozen_rows.csv.gz'),index=False)
    np.savez_compressed(O/(role+'_frozen_predictions.npz'),baseline=base,candidate=prediction,eligible=eligible,outside=mask_outside)
    source_paths=[Path(__file__),O/'policy.json',B/'target_features.py',B/'target_frozen_model.json',B/'target_train_results.json',
      O/(role+'_features.csv.gz'),O/(role+'_features_freeze.json'),W/'work/v32_validation/x_metadata.npz',
      W/'work/v33_fallback_validation/validation_masks.npz',W/'work/v25/refined.pkl',W/('work/v32_validation/'+role+'/all_pairs.json'),
      W/('work/v38_calendar/hybrid_validation/'+role+'_blocks.json'),W/('work/v38_calendar/hybrid_validation/'+role+'_predictions.npz'),
      W/'work/v38_calendar/factor_date_map.csv',W/'work/v38_calendar/calendars_corrected_2025.npz',B/'market_returns.csv',
      O/(role+'_frozen_rows.csv.gz'),O/(role+'_frozen_predictions.npz')]
    freeze=dict(role=role,targets_accessed=False,hashes={str(p.relative_to(W)):sha(p) for p in source_paths},
      all_rows=len(rr),primary_rows=int(rr.primary.sum()),outside_rows=int(rr.outside.sum()),eligible_rows=int(rr.eligible.sum()),
      eligible_primary_rows=int((rr.eligible&rr.primary).sum()),changes=int((rr.baseline!=rr.candidate).sum()),
      changed_chains=sorted(map(int,rr.loc[rr.baseline!=rr.candidate,'chain'].unique())),
      feature_coverage=ff['coverage'],train_eval_components_disjoint=True,train_eval_row_ids_disjoint=True,
      training_components=sorted(map(int,train_comps)),eval_feature_components=sorted(map(int,eval_comps)))
    write(O/(role+'_freeze.json'),freeze)
    print(json.dumps({k:v for k,v in freeze.items() if k!='hashes'},indent=2),flush=True)

def labels(ids):
    permitted=set(map(int,ids));found={}
    with open('data/y_train_Ppwhaz8.csv',newline='') as f:
        reader=csv.reader(f);assert next(reader)==['ROW_ID','target']
        for row in reader:
            rid=int(row[0])
            if rid in permitted:
                assert rid not in found
                found[rid]=float(row[1])
    assert set(found)==permitted
    result=np.array([found[int(r)] for r in ids]);assert np.isfinite(result).all()
    return result>0

def metrics(q):
    if not len(q):return dict(rows=0,dates=0,chains=0,changes=0,wins=0,losses=0,net=0,baseline_accuracy=None,candidate_accuracy=None,gain=None)
    b=q.baseline.to_numpy()==q.truth.to_numpy();p=q.candidate.to_numpy()==q.truth.to_numpy()
    return dict(rows=len(q),dates=int(q.TS.nunique()),chains=int(q.chain.nunique()),changes=int((q.baseline!=q.candidate).sum()),
      wins=int((p&~b).sum()),losses=int((~p&b).sum()),net=int(p.sum()-b.sum()),
      baseline_accuracy=float(b.mean()),candidate_accuracy=float(p.mean()),gain=float(p.mean()-b.mean()))

def bootstrap(q):
    if not len(q):return dict(blocks=0,chains=0,interval95=[None,None])
    q=q.copy();q['gain']=(q.candidate==q.truth).astype(int)-(q.baseline==q.truth).astype(int)
    strata=[c.groupby('temporal_block').agg(gain=('gain','sum'),n=('ROW_ID','count')).to_numpy(dtype=float) for _,c in q.groupby('chain')]
    rng=np.random.default_rng(39039);dist=[]
    for _ in range(10000):
        s=np.sum([a[rng.integers(len(a),size=len(a))].sum(0) for a in strata],axis=0)
        dist.append(s[0]/s[1])
    return dict(blocks=sum(map(len,strata)),chains=len(strata),interval95=np.quantile(dist,[.025,.975]).tolist(),
      draw_count=10000,seed=39039,method='Paired 20-session blocks stratified by chain; excludes between-chain uncertainty.')

def evaluate(role):
    auth=json.loads((O/'authorization.json').read_text());assert role in auth['allowed_roles']
    assert auth['written_by']=='root' and auth['TRAIN_gate_verified'] is True
    if role=='final':assert json.loads((O/'dev_metrics.json').read_text())['gate']['passed']
    f=json.loads((O/(role+'_freeze.json')).read_text())
    for p,h in f['hashes'].items():assert sha(W/p)==h,(p,'hash changed since freeze')
    q=pd.read_csv(O/(role+'_frozen_rows.csv.gz'));q['truth']=labels(q.ROW_ID)
    primary=q[q.primary];assert len(primary)==EXPECTED[role]
    eligible=primary[primary.eligible];b=bootstrap(eligible)
    result=dict(role=role,all=metrics(q),primary=metrics(primary),eligible=metrics(eligible),outside=metrics(primary[primary.outside]),
      unchanged=metrics(primary[~primary.eligible]),dense=metrics(primary[primary.dense]),
      primary_bootstrap=bootstrap(primary),eligible_bootstrap=b,
      by_group={str(k):metrics(c) for k,c in primary.groupby('GROUP')},
      by_chain={str(k):metrics(c) for k,c in primary.groupby('chain')},
      by_component={str(k):metrics(c) for k,c in primary.groupby('component')},
      by_date={str(k):metrics(c) for k,c in eligible.groupby('TS')},
      eligible_by_group={str(k):metrics(c) for k,c in eligible.groupby('GROUP')},
      by_temporal_block={str(k):metrics(c) for k,c in eligible.groupby(['chain','temporal_block'])},
      limitation=policy()['limitation'])
    positive=sum(c['net']>0 for c in result['by_chain'].values());changed=sum(c['changes']>0 for c in result['by_chain'].values())
    lo=b['interval95'][0]
    result['gate']=dict(passed=bool(result['primary']['net']>0 and lo is not None and lo>0),
      positive_chains=positive,changed_chains=changed,multiple_positive_chains=positive>1,
      criterion=policy()['gate_dev'],between_chain_robustness_established=False)
    result['freeze_sha256']=sha(O/(role+'_freeze.json'))
    write(O/(role+'_metrics.json'),result)
    q.to_csv(O/(role+'_evaluated_rows.csv.gz'),index=False)
    print(json.dumps({k:result[k] for k in ['role','primary','eligible','outside','by_group','by_chain','eligible_bootstrap','gate']},indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['features','prepare','evaluate']);p.add_argument('role',choices=['dev','final']);a=p.parse_args()
    O.mkdir(parents=True,exist_ok=True)
    if not (O/'policy.json').exists():write(O/'policy.json',policy())
    {'features':prepare_features,'prepare':prepare,'evaluate':evaluate}[a.action](a.role)
