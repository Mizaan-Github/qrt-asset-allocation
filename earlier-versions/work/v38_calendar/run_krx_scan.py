import json, hashlib, time
from pathlib import Path
import numpy as np
from alignment import search_segment, DEFAULTS

base = Path(__file__).resolve().parent
out=base/'krx';out.mkdir(exist_ok=True)
z = np.load(base/'prepared_segments.npz')
calendar = np.load(base/'calendars_krx.npz')
metadata = json.loads((base/'segment_metadata.json').read_text())
manifest = {'purpose':'X-only TRAIN exploratory revision XNYS to XKRX',
            'defaults':DEFAULTS, 'source_sha256':hashlib.sha256((base/'alignment.py').read_bytes()).hexdigest(),
            'segments_sha256':hashlib.sha256((base/'prepared_segments.npz').read_bytes()).hexdigest(),
            'calendar_sha256':hashlib.sha256((base/'calendars_krx.npz').read_bytes()).hexdigest(),
            'calendar_names':calendar['names'].tolist(),
            'selection':'Same first-half search as original; require independent chains to confirm revised hypothesis',
            'parameter_search':'No numeric parameter changes'}
(out/'scan_policy.json').write_text(json.dumps(manifest,indent=2))
results = []
for row in metadata:
    key=row['key']; start=time.time()
    segment={k:z[key+'_'+k] for k in ['presence','pulse','active','date_ids']}
    res=search_segment(segment,calendar['dates'],calendar['open'],top_k=10)
    results.append(dict(metadata=row,alignment=res))
    (out/'scan_results.json').write_text(json.dumps(results,indent=2))
    print(key,round(time.time()-start,3),json.dumps(res.get('candidates',[{}])[0]),flush=True)
