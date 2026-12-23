"""Audit calendar native lag against X-only frozen overlap evidence, no targets."""
import json,sys,numpy as np
from pathlib import Path
B=Path(__file__).resolve().parents[1];O=Path(__file__).resolve().parent
cp=Path(sys.argv[1]) if len(sys.argv)>1 else B/'calendars_krx.npz';z=np.load(cp);cal=z['dates'];F=z['open'];C=F.cumsum(0)
a=json.load(open(O/'unmerge_results.json'));lookup={q['id']:np.where(cal==np.datetime64(q['date']))[0][0] for q in a['dates']}
E=json.load(open('work/v32_forensics/v31_overlap_evidence.json'))
rows=[]
for q in E:
 if q['mode']!='window' or q['date'] not in lookup or q['successor'] not in lookup:continue
 gi=q['group']-1;ai=lookup[q['date']];bi=lookup[q['successor']];pred=int(C[bi,gi]-C[ai,gi])
 rows.append(dict(date=q['date'],successor=q['successor'],group=q['group'],v31lag=q['lag'],calendar_lag=pred,rows=q['rows'],min_correlation=q['min_correlation']))
strong=[r for r in rows if r['min_correlation'] is not None and r['min_correlation']>=.7];bad=[r for r in strong if r['v31lag']!=r['calendar_lag']]
result=dict(n=len(rows),strong=len(strong),strong_bad=bad,all_rows=rows,lag_distribution={str(k):sum(r['rows'] for r in rows if r['calendar_lag']==k) for k in sorted({r['calendar_lag'] for r in rows})})
(O/'lag_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='all_rows'},indent=2))
