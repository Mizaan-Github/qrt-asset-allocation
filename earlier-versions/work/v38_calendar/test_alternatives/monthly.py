"""Limited X-only monthly scheduling families. Fit first 59, report heldout once."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from alignment import weekday,diagnostics
B=Path(__file__).resolve().parents[1]; O=Path(__file__).resolve().parent
CP=Path(sys.argv[1]) if len(sys.argv)>1 else B/'calendars_krx.npz'
policy={'calendar':str(CP),'calendar_sha':hashlib.sha256(CP.read_bytes()).hexdigest(),'split':59,'families':['monthly day 1..31 rolled forward/backward to weekday or Asian union','monthly nth weekday or union session from beginning/end, n 1..20'],'phase':0,'presence_false_absence':.02,'presence_false_presence':.05,'pulse_error':.15,'pulse_weight':.2,'selection':'max first59 LL across all family/anchor/start candidates; heldout not used for ranking','targets_used':False}
(O/'policy.json').write_text(json.dumps(policy,indent=2))
x=np.load(B/'test_monthly/observations.npz');m=x['presence'];e=x['pulse'];n=len(m);cut=59
c=np.load(CP);dates=c['dates']; flags=c['open']; wd=weekday(dates);un=flags.any(axis=1);months=dates.astype('datetime64[M]');ums=np.unique(months)
# discard final or initial incomplete months: calendars currently exact full months.
monthranges=[np.where(months==mo)[0] for mo in ums]
seqs=[];keys=[]
for clock,keep in [('weekday',wd<5),('union',un)]:
 for side in ['begin','end']:
  for rank in range(1,21):
   ix=[]
   for mr in monthranges:
    a=mr[keep[mr]];ix.append(a[min(rank,len(a))-1] if side=='begin' else a[max(0,len(a)-rank)])
   seqs.append(ix);keys.append((clock,side,rank))
 for roll in ['forward','backward']:
  for dom in range(1,32):
   ix=[]
   for mr in monthranges:
    raw=mr[min(dom,len(mr))-1]
    if roll=='forward':
     a=np.where(keep[raw:])[0]; value=raw+a[0] if len(a) else -1
    else:
     a=np.where(keep[:raw+1])[0];value=a[-1] if len(a) else -1
    ix.append(value)
   seqs.append(ix);keys.append((clock,roll,dom))
allr=[]
for key,seq in zip(keys,seqs):
 seq=np.array(seq)
 for start in range(len(seq)-n+1):
  ix=seq[start:start+n]
  if np.any(ix<0) or len(np.unique(ix))<n:continue
  pred=flags[ix[:cut]]; p=np.where(pred,.02,.95)
  ll=np.where(~m[:cut],np.log(p),np.log1p(-p)).sum()+.2*np.where((wd[ix[:cut]]==0)==e[:cut],np.log(.85),np.log(.15)).sum()
  allr.append((float(ll),key,start,ix))
allr.sort(key=lambda v:v[0],reverse=True);out=[]
for score,key,start,ix in allr[:10]:
 out.append(dict(score=score,family=key,start=str(dates[ix[0]]),fit=diagnostics(m[:cut],e[:cut],flags[ix[:cut]],dates[ix[:cut]],np.ones(4,bool),0),check=diagnostics(m[cut:],e[cut:],flags[ix[cut:]],dates[ix[cut:]],np.ones(4,bool),0),dates=list(dates[ix].astype(str))))
result=dict(n_candidates=len(allr),candidates=out)
(O/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(n_candidates=len(allr),top={k:v for k,v in out[0].items() if k!='dates'}),indent=2))
