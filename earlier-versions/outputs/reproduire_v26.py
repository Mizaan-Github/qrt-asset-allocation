"""Recreate the v26 CSV using Python's standard library.
Usage: python reproduire_v26.py --x-test /path/to/X_test_1zTtEnD.csv
Keep the v25 CSV and qrt_v26_corrections.json beside this script.
"""
import argparse,csv,json,math
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--x-test',type=Path,required=True);p.add_argument('--output',type=Path);args=p.parse_args();root=Path(__file__).resolve().parent
 corrections=json.loads((root/'qrt_v26_corrections.json').read_text());mapping={(d['date'],d['group']):d for d in corrections}
 with args.x_test.open(newline='') as f:rows=list(csv.DictReader(f))
 snapshots={(r['TS'],r['ALLOCATION']):r for r in rows}
 with (root/'submission_qrt_v25_groupes.csv').open(newline='') as f:base=list(csv.DictReader(f))
 original={r['ROW_ID']:r['prediction'] for r in base};pred=dict(original)
 for r in rows:
  d=mapping.get((r['TS'],int(float(r['GROUP']))))
  if d is None:continue
  nxt=snapshots.get((d['successor'],r['ALLOCATION']))
  if nxt is None:continue
  v=nxt[f"RET_{d['lag']}"]
  if not v:continue
  value=float(v)
  if math.isfinite(value):pred[r['ROW_ID']]=str(int(value>0))
 assert len(base)==31870 and len(pred)==31870 and set(pred.values())=={'0','1'}
 assert [r['ROW_ID'] for r in base]==[r['ROW_ID'] for r in rows]
 dest=args.output or root/'submission_qrt_v26_appariements.csv'
 with dest.open('w',newline='') as f:
  writer=csv.writer(f,lineterminator='\n');writer.writerow(['ROW_ID','prediction']);writer.writerows((r['ROW_ID'],pred[r['ROW_ID']]) for r in base)
 print(dest,'changes',sum(pred[k]!=original[k] for k in pred))
if __name__=='__main__':main()
