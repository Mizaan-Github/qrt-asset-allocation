"""Release the exact audited research bytes; never overwrite a submission."""
import csv,json,hashlib
from pathlib import Path
B=Path(__file__).resolve().parent;O=Path('outputs/experimental')
src=B/'candidate/candidate_v38.csv';audit=B/'candidate/independent_audit.json'
assert audit.exists(), 'Independent audit required'
a=json.loads(audit.read_text());s=json.loads((B/'candidate/summary.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(src)==s['sha256']=='d1ec0a966133f37189203a2c9fb0b6678d84ea8503d61e1d4e002cf639f9da17'
# Audit approval is supplied explicitly after the root inspects its full report.
approval=B/'candidate/release_approval.json'
assert approval.exists()
p=json.loads(approval.read_text())
assert p['candidate_sha256']==sha(src) and p['audit_sha256']==sha(audit) and p['independent_reproduction_passed'] is True
dest=O/'submission_qrt_v38_experimental.csv'
if dest.exists():assert dest.read_bytes()==src.read_bytes(), 'Do not overwrite an existing submission'
else:
 with dest.open('xb') as f:f.write(src.read_bytes())
rows=list(csv.DictReader(dest.open()))
sample=list(csv.DictReader(open('data/sample_submission_SpGVFuH.csv')))
assert len(rows)==31870 and [r['ROW_ID'] for r in rows]==[r['ROW_ID'] for r in sample]
assert len(set(r['ROW_ID'] for r in rows))==31870 and all(r['prediction'] in ('0','1') for r in rows)
control={**s,'status':'EXPERIMENTAL: fixed local validation positive on two confirmed chains; robust promotion criteria not met',
 'submission_file':str(dest.resolve()),'submission_sha256':sha(dest),'audit_sha256':sha(audit),
 'public_score':None,'private_score':None,'submitted':False,'no_public_score_row_selection':True,
 'validation':json.loads((B/'hybrid_validation/integrity.json').read_text())['independent_metrics'],
 'limitations':['Only two calendar-confirmed chains','Historical validation exposure','Known successors in validation','Bootstrap intervals include zero','Weak calendar overlap in two Hong Kong blocks','Broad weak fallback changes'],
 'validation_report':str((B/'hybrid_validation/REPORT.md').resolve()),'user_note':str(Path('outputs/NOTE_QRT_v38.md').resolve())}
(O/'qrt_v38_experimental_controls.json').write_text(json.dumps(control,indent=2)+'\n')
print(json.dumps({k:control[k] for k in ['submission_file','submission_sha256','rows','changes','positive','status']},indent=2))
