"""Reproduce v27 from original X_test and frozen, documented decisions.

Usage: python reproduire_v27.py --x-test /path/to/X_test_1zTtEnD.csv
Keep the v26 CSV and qrt_v27_{corrections,normalisation}.json beside this file.
Only Python's standard library is required; no model fitting or public score.
"""
import argparse,csv,json,math,struct
from pathlib import Path

def f32(x):
    return struct.unpack('f',struct.pack('f',x))[0]

def main():
    p=argparse.ArgumentParser();p.add_argument('--x-test',type=Path,required=True);p.add_argument('--output',type=Path);a=p.parse_args();root=Path(__file__).resolve().parent
    corrections=json.loads((root/'qrt_v27_corrections.json').read_text());normalizers=json.loads((root/'qrt_v27_normalisation.json').read_text())
    mapping={(d['date'],d['group']):d for d in corrections}
    with a.x_test.open(newline='') as f:rows=list(csv.DictReader(f))
    snapshots={(r['TS'],r['ALLOCATION']):r for r in rows}
    with (root/'submission_qrt_v26_appariements.csv').open(newline='') as f:base=list(csv.DictReader(f))
    original={r['ROW_ID']:int(r['prediction']) for r in base};pred=dict(original)
    for r in rows:
        d=mapping.get((r['TS'],int(float(r['GROUP']))))
        if d is None:continue
        nxt=snapshots.get((d['successor'],r['ALLOCATION']))
        if nxt is None:continue
        lag=d['hard_lag']
        if lag is not None:value=float(nxt[f'RET_{lag}'])
        else:
            terms=[]
            for lag,weight in zip(range(15,21),d['lag_probabilities']):
                v=f32(float(nxt[f'RET_{lag}']));v=f32(v/normalizers[r['ALLOCATION']]);terms.append(weight*math.tanh(f32(5*v)))
            value=sum(terms)
        if math.isfinite(value):pred[r['ROW_ID']]=int(value>0)
    assert len(base)==31870 and len(pred)==31870 and set(pred.values())=={0,1}
    assert [r['ROW_ID'] for r in base]==[r['ROW_ID'] for r in rows]
    dest=a.output or root/'submission_qrt_v27_coherence.csv'
    with dest.open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['ROW_ID','prediction']);w.writerows((r['ROW_ID'],pred[r['ROW_ID']]) for r in base)
    print(dest,'changes',sum(pred[k]!=original[k] for k in pred))

if __name__=='__main__':main()
