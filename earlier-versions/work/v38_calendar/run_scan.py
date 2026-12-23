import json, hashlib, time
from pathlib import Path
import numpy as np
from alignment import search_segment, DEFAULTS

out = Path(__file__).resolve().parent
z = np.load(out/'prepared_segments.npz')
calendar = np.load(out/'calendars.npz')
metadata = json.loads((out/'segment_metadata.json').read_text())
manifest = {'purpose':'X-only TRAIN calendar identification, not target prediction',
            'defaults':DEFAULTS, 'source_sha256':hashlib.sha256((out/'alignment.py').read_bytes()).hexdigest(),
            'segments_sha256':hashlib.sha256((out/'prepared_segments.npz').read_bytes()).hexdigest(),
            'calendar_sha256':hashlib.sha256((out/'calendars.npz').read_bytes()).hexdigest(),
            'calendar_names':calendar['names'].tolist(),
            'candidate_selection':'First half only; second half fixed check, no reranking',
            'parameter_search':'None beyond declared calendar start, market permutation and soft pulse weekday'}
(out/'scan_policy.json').write_text(json.dumps(manifest,indent=2))
results = []
for row in metadata:
    key=row['key']; start=time.time()
    segment={k:z[key+'_'+k] for k in ['presence','pulse','active','date_ids']}
    res=search_segment(segment,calendar['dates'],calendar['open'],top_k=10)
    results.append(dict(metadata=row,alignment=res))
    (out/'scan_results.json').write_text(json.dumps(results,indent=2))
    print(key,round(time.time()-start,3),json.dumps(res.get('candidates',[{}])[0]),flush=True)
