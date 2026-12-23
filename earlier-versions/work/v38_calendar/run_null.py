import json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from alignment import search_corrected_null

OUT=Path(__file__).resolve().parent

def task(row):
    key=row['key'];z=np.load(OUT/'prepared_segments.npz');cal=np.load(OUT/'calendars.npz')
    segment={k:z[key+'_'+k] for k in ['presence','pulse','active','date_ids']}
    start=time.time()
    r=search_corrected_null(segment,cal['dates'],cal['open'],n_permutations=99,seed=38001+row['chain'])
    r['elapsed_seconds']=time.time()-start;r['segment']=key
    (OUT/('null_'+key+'.json')).write_text(json.dumps(r,indent=2))
    return r

if __name__=='__main__':
    rows=json.loads((OUT/'segment_metadata.json').read_text())
    results=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(task,r):r for r in rows}
        for future in as_completed(jobs):
            r=future.result();results.append(r)
            print(r['segment'],r['observed_check_statistic'],r['empirical_p'],r['elapsed_seconds'],flush=True)
            (OUT/'null_summary.json').write_text(json.dumps([{k:r[k] for k in ['segment','observed_check_statistic','empirical_p','n_permutations','seed','elapsed_seconds']} for r in results],indent=2))
