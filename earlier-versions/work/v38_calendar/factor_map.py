"""Create the conservative absolute TRAIN/DEV/FINAL map, using X-only evidence.

Do not include adaptive clock repairs or partly matching chains. No labels read.
"""
import csv, json, hashlib
from pathlib import Path
import numpy as np

B = Path(__file__).resolve().parent
C = np.load(B / 'calendars_krx.npz')
Z = np.load(B / 'prepared_segments.npz')
R = json.loads((B / 'krx/scan_results.json').read_text())
rows = []
included = []
for r in R:
    m = r['metadata']; q = r['alignment']['candidates'][0]
    exact = all(q[part][name] == 0 for part in ['fit', 'check']
                for name in ['closure_fn', 'closure_fp', 'pulse_fn', 'pulse_fp'])
    if not exact:
        continue
    assert q['mapping'] == [0, 1, 2, 3] and q['phase'] == 0
    key = m['key']; ids = Z[key + '_date_ids']; active = Z[key + '_active']
    dates = C['dates'][C['open'][:, active].any(1)]
    real = dates[q['start']:q['start'] + len(ids)]
    rows.extend(dict(TS='DATE_%04d' % (int(i) + 1), calendar_date=str(d),
                     role='TRAIN', chain=str(m['chain']),
                     selection='Calendar discovery; entire chain exact on X')
                for i, d in zip(ids, real))
    included.append(key)
with (B / 'confirmation/confirmed_date_map.csv').open() as f:
    rows.extend(csv.DictReader(f))
assert len({r['TS'] for r in rows}) == len(rows)
assert len({r['calendar_date'] for r in rows}) == len(rows)
rows.sort(key=lambda r: (r['role'], r['calendar_date']))
out = B / 'factor_date_map.csv'
with out.open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['TS', 'calendar_date', 'role', 'chain', 'selection'])
    w.writeheader(); w.writerows(rows)
(B / 'factor_date_map.json').write_text(json.dumps(dict(
    rows=len(rows), train_chains=included,
    by_role={role: sum(r['role'] == role for r in rows) for role in sorted({r['role'] for r in rows})},
    target_data_read=False,
    excluded='Failed or partial calendar matches and post-hoc c3 clock repair',
    map_sha256=hashlib.sha256(out.read_bytes()).hexdigest()), indent=2))
print((B / 'factor_date_map.json').read_text())
