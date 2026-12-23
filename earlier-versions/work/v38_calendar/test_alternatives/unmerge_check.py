"""Diagnostic restoration of distinct complementary snapshots at predicted consecutive holidays.
Schedule start/cadence held fixed from prefix. This is adaptive X-only chronology diagnosis,
not untouched validation of the original fused model. No Y or predicted target labels.
"""
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
B=Path(__file__).resolve().parents[1];O=Path(__file__).resolve().parent
sys.path.insert(0,str(B));from alignment import diagnostics,weekday
cp=Path(sys.argv[1]) if len(sys.argv)>1 else B/'calendars_krx.npz';z=np.load(cp);keep=z['open'].any(1);d=z['dates'][keep];f=z['open'][keep]
path=json.load(open('work/v32_forensics/v31_global_chronology.json'))['path'];pos=path.index('DATE_2616');path.insert(pos+1,'DATE_2602')
X=pd.read_csv('data/X_test_1zTtEnD.csv',usecols=['TS','GROUP','SIGNED_VOLUME_1'])
count=X.groupby(['TS','GROUP']).size().unstack().reindex(path,columns=[1,2,3,4]).fillna(0).to_numpy();sv=X.groupby(['TS','GROUP']).SIGNED_VOLUME_1.count().unstack().reindex(path,columns=[1,2,3,4]).fillna(0).to_numpy()
m=count>=20;e=((sv/np.maximum(count,1)>.9)&m).any(1)
st=np.where(d==np.datetime64('2016-01-04'))[0][0];n=min(len(path),(len(d)-st-1)//21+1);ix=st+21*np.arange(n);pred=f[ix];obs=m[:n];pulse=e[:n]
mm=np.where((pred!=obs).any(1)|((weekday(d[ix])==0)!=pulse))[0]
result=dict(start='2016-01-04',step=21,clock='Asian union',unmerge='DATE_2616 followed by DATE_2602',n=int(n),fit=diagnostics(obs[:59],pulse[:59],pred[:59],d[ix[:59]],np.ones(4,bool),0),adaptive_check=diagnostics(obs[59:],pulse[59:],pred[59:],d[ix[59:]],np.ones(4,bool),0),mismatches=[dict(position=int(p),id=path[p],date=str(d[ix[p]]),presence=obs[p].astype(int).tolist(),pred_presence=pred[p].astype(int).tolist(),pulse=bool(pulse[p]),pred_pulse=bool(weekday(d[ix[p]])==0)) for p in mm],dates=[dict(id=path[i],date=str(d[ix[i]])) for i in range(n)])
(O/'unmerge_results.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='dates'},indent=2))
