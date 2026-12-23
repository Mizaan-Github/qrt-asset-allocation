"""Reproduce v28 from X_test and frozen model decisions, using standard Python.
Keep the v27 CSV, qrt_v28_corrections.json and qrt_v27_normalisation.json nearby.
"""
import argparse,csv,json,math,struct
from pathlib import Path

def f32(x):return struct.unpack('f',struct.pack('f',x))[0]

def main():
 p=argparse.ArgumentParser();p.add_argument('--x-test',type=Path,required=True);p.add_argument('--output',type=Path);a=p.parse_args();root=Path(__file__).resolve().parent
 decisions=json.loads((root/'qrt_v28_corrections.json').read_text());normalizers=json.loads((root/'qrt_v27_normalisation.json').read_text());mapping={(d['date'],d['group']):d for d in decisions}
 with a.x_test.open(newline='') as f:rows=list(csv.DictReader(f))
 snapshots={(r['TS'],r['ALLOCATION']):r for r in rows}
 with (root/'submission_qrt_v27_coherence.csv').open(newline='') as f:base=list(csv.DictReader(f))
 original={r['ROW_ID']:int(r['prediction']) for r in base};pred=dict(original)
 for r in rows:
  d=mapping.get((r['TS'],int(float(r['GROUP']))))
  if d is None:continue
  nxt=snapshots.get((d['successor'],r['ALLOCATION']))
  if nxt is None:continue
  value=0.0
  for lag,weight in zip(range(15,21),d['lag_probabilities']):
   v=f32(float(nxt[f'RET_{lag}']));v=f32(v/normalizers[r['ALLOCATION']]);value+=weight*math.tanh(f32(5*v))
  if math.isfinite(value):pred[r['ROW_ID']]=int(value>0)
 assert len(base)==31870 and len(pred)==31870 and set(pred.values())=={0,1}
 assert [r['ROW_ID'] for r in base]==[r['ROW_ID'] for r in rows]
 dest=a.output or root/'submission_qrt_v28_specialisee.csv'
 with dest.open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(['ROW_ID','prediction']);w.writerows((r['ROW_ID'],pred[r['ROW_ID']]) for r in base)
 print(dest,'changes',sum(pred[k]!=original[k] for k in pred))

if __name__=='__main__':main()
