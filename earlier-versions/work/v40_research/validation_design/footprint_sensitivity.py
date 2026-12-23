"""X-only sensitivity: full foreign-return intervals versus domestic purge."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

O=Path(__file__).resolve().parent
W=O.parents[2]
C=np.load(W/'work/v38_calendar/calendars_corrected_2025.npz')
N=[C['dates'][C['open'][:,g]] for g in range(4)]

def multi_footprint(day,group):
    home=N[int(group)-1]
    p=np.searchsorted(home,np.datetime64(day))
    assert home[p]==np.datetime64(day)
    # Twenty observed return intervals plus the next target interval span from
    # close t-20 through close t+1. Return timestamps exclude the prior endpoint.
    lo,hi=home[p-20],home[p+1]
    result=set()
    for j,n in enumerate(N):
        a=np.searchsorted(n,lo,side='right')-1
        b=np.searchsorted(n,hi,side='right')-1
        result.update((j+1,str(v)) for v in n[a+1:b+1])
    return result

def aggregate(table):
    return set().union(*(multi_footprint(d,g) for d,g in table[['calendar_date','GROUP']].drop_duplicates().itertuples(index=False,name=None)))

def main():
    V=W/'work/v39_external'
    train=pd.read_csv(V/'target_train_features.csv.gz',usecols=['calendar_date','GROUP'])
    dev=pd.read_csv(V/'validation/dev_features.csv.gz',usecols=['calendar_date','GROUP'])
    final=pd.read_csv(V/'validation/final_features.csv.gz',usecols=['calendar_date','GROUP'])
    c9=pd.read_csv(O/'supplementary_c9_all_inputs.csv.gz')
    train_fp=aggregate(train);dev_fp=aggregate(dev)
    old_fp=dev_fp|aggregate(final)|aggregate(c9)
    report={'targets_accessed':False,'candidate_model_accessed':False,'scope':'Extra sensitivity only; original locked masks unchanged. Shared return timestamps, not merely shared price endpoints.'}
    new_fp={}
    for name in ('dev_c16_s0','final_c17_s0'):
        q=pd.read_csv(O/f'{name}_inputs.csv.gz')
        train_bad=[];old_bad=[]
        for r in q.itertuples(index=False):
            footprint=multi_footprint(r.calendar_date,r.GROUP)
            train_bad.append(bool(footprint&train_fp));old_bad.append(bool(footprint&old_fp))
        new_fp[name]=aggregate(q)
        q['multi_overlap_train']=train_bad;q['multi_overlap_old_validation']=old_bad
        q[['ROW_ID','TS','GROUP','calendar_date','multi_overlap_train','multi_overlap_old_validation']].to_csv(O/f'{name}_foreign_footprint.csv',index=False)
        report[name]={'rows':len(q),'train_overlapping_rows':int(sum(train_bad)),'old_validation_overlapping_rows':int(sum(old_bad)),'additional_removal_rows':int((np.asarray(train_bad)|np.asarray(old_bad)).sum())}
    report['between_new_period_return_overlap']=len(new_fp['dev_c16_s0']&new_fp['final_c17_s0'])
    c9['multi_overlap_dev']=[bool(multi_footprint(r.calendar_date,r.GROUP)&dev_fp) for r in c9.itertuples(index=False)]
    c9.loc[c9.multi_overlap_dev,['ROW_ID','TS','GROUP','calendar_date','known_outside']].to_csv(O/'c9_extra_foreign_overlap_rows.csv',index=False)
    report['c9_after_locked_350_purge']={'all_rows':len(c9),'additional_all_rows_overlapping_DEV':int(c9.multi_overlap_dev.sum()),'main_eligible_rows':int(c9.known_outside.sum()),'additional_main_rows_overlapping_DEV':int((c9.multi_overlap_dev&c9.known_outside).sum())}
    (O/'foreign_footprint_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
