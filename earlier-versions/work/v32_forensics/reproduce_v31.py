"""Reconstruct supplied v31 exactly from X_test and inferred frozen rules.

This reproduces predictions, not the unavailable algorithm selecting successors.
"""
import argparse,csv,hashlib,json,math
from pathlib import Path
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--x-test',type=Path,default=Path('data/X_test_1zTtEnD.csv'));p.add_argument('--output',type=Path,default=HERE/'submission_v31_reproduced.csv');args=p.parse_args()
rows=list(csv.DictReader(args.x_test.open(newline='')));lookup={(r['TS'],r['ALLOCATION']):r for r in rows}
rules={(r['date'],r['group']):r for r in json.loads((HERE/'v31_frozen_rules.json').read_text())}
meta=json.loads((HERE/'v31_frozen_metadata.json').read_text());fallback=[]
with args.output.open('w',newline='') as f:
 w=csv.writer(f,lineterminator=meta['line_ending']);w.writerow(['ROW_ID','prediction'])
 for r in rows:
  rule=rules[r['TS'],int(r['GROUP'])];dest=lookup.get((rule['successor'],r['ALLOCATION']));value=float(dest[f"RET_{rule['lag']}"]) if dest is not None and dest[f"RET_{rule['lag']}"] else float('nan')
  if not math.isfinite(value):value=float(r['RET_1']);fallback.append(int(r['ROW_ID']))
  w.writerow([r['ROW_ID'],int(value>0)])
sha=hashlib.sha256(args.output.read_bytes()).hexdigest()
assert sha==meta['sha256'],f'Unexpected output SHA {sha}'
print('Exact byte-for-byte v31 reproduction:',sha)
print('Missing destination-row fallback IDs:',fallback)
