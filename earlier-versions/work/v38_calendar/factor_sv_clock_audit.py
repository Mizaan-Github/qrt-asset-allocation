"""X-only audit of lag columns' local-session calendar, no target access."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import json
from pathlib import Path
import numpy as np
import pandas as pd

B = Path(__file__).resolve().parent
mp = pd.read_csv(B / 'factor_date_map.csv')
cols = ['SIGNED_VOLUME_%d' % i for i in range(1, 21)]
pieces = []
for x in pd.read_csv('data/X_train_9xQjqvZ.csv',
                     usecols=['TS', 'GROUP'] + cols, chunksize=40000):
    pieces.append(x[x.TS.isin(mp.TS)])
X = pd.concat(pieces, ignore_index=True)
frac = X.groupby(['TS', 'GROUP'])[cols].agg(lambda a: a.notna().mean())
dates_by_id = dict(zip(mp.TS, np.array(mp.calendar_date, dtype='datetime64[D]')))
C = np.load(B / 'calendars_krx.npz')
out = []
for g in [1, 2, 3, 4]:
    f = frac.xs(g, level='GROUP'); actual = f.to_numpy() > .9
    d = np.array([dates_by_id[i] for i in f.index])
    native = C['dates'][C['open'][:, g-1]]
    pos = np.searchsorted(native, d)
    assert np.all(native[pos] == d)
    for shift in [0, 1]:
        rd = native[pos[:, None] - np.arange(20)[None, :] - shift]
        monday = (rd.astype('int64') + 3) % 7 == 0
        out.append(dict(group=g, shift=shift, cells=int(actual.size),
                        tp=int((actual & monday).sum()),
                        fp=int((actual & ~monday).sum()),
                        fn=int((~actual & monday).sum()),
                        tn=int((~actual & ~monday).sum()),
                        by_lag_errors=(actual != monday).sum(0).tolist(),
                        ambiguous_fraction_cells=int(((f.to_numpy() > .1) & (f.to_numpy() < .9)).sum())))
(B / 'factor_sv_clock_audit.json').write_text(json.dumps(dict(
    raw_columns=['TS', 'GROUP'] + cols, target_data_read=False,
    hypothesis='Each finite SV_i identifies a Monday on that market native calendar; shift 0 means SV_1 = snapshot day',
    results=out), indent=2))
print(json.dumps(out, indent=2))
