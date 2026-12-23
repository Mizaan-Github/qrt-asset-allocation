import csv,json,hashlib,math
from collections import defaultdict
from pathlib import Path
OUT=Path('work/v32_forensics')
rows=json.load(open(OUT/'v31_inferred_reads.json'));rules=[]
for r in rows:
 c=r['exact_candidates'][0] if r['exact_candidates'] else dict(successor=r['best_successor'],lag=r['best_lag'])
 rules.append(dict(date=r['date'],group=r['group'],successor=c['successor'],lag=c['lag'],mode='momentum' if c['successor']==r['date'] and c['lag']==1 else 'window',rows=r['rows']))
json.dump(rules,open(OUT/'v31_frozen_rules.json','w'),indent=2)
raw=Path('data/submission_qrt_v31.csv').read_bytes()
json.dump(dict(sha256=hashlib.sha256(raw).hexdigest(),line_ending='\r\n' if b'\r\n' in raw else '\n'),open(OUT/'v31_frozen_metadata.json','w'),indent=2)
current={(r['i']-2522,g):r['j']-2522 for r in json.load(open('work/v16_map.json')) for g in range(1,5)}
for version in [26,27,28,29]:
 for r in json.load(open(f'outputs/qrt_v{version}_corrections.json')):
  current[int(r['date'][5:])-2523,r['group']]=int(r['successor'][5:])-2523
changes=[]
for r in rules:
 old=current[int(r['date'][5:])-2523,r['group']]+2523
 if r['mode']=='window' and int(r['successor'][5:])!=old:changes.append({**r,'v29_successor':f'DATE_{old:04d}'})
json.dump(changes,open(OUT/'v31_successor_changes_vs_v29.json','w'),indent=2)
print('successor changes',len(changes),'source dates',len({r['date'] for r in changes}))
for d in sorted({r['date'] for r in changes}):print(d,[(r['group'],r['v29_successor'],r['successor'],r['lag']) for r in changes if r['date']==d])
adj=defaultdict(set)
for r in rules:
 if r['mode']=='window':adj[r['date']].add(r['successor'])
print('distinct source dates with windows',len(adj))
back=defaultdict(set)
for i,js in adj.items():
 for j in js:back[j].add(i)
print('duplicate destinations',{j:sorted(ii) for j,ii in back.items() if len(ii)>1})
