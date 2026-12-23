"""Download a fixed public-data universe; no challenge rows or targets sent/read."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,urllib.request,urllib.parse,datetime,hashlib
from zoneinfo import ZoneInfo
import pandas as pd
import numpy as np
B=Path(__file__).resolve().parent;W=B.parents[1];D=B/'domestic_pair/data';D.mkdir(parents=True,exist_ok=True)
spec=[(1,'1306.T','TOPIX ETF','adjclose'),(2,'^HSCE','Hang Seng China Enterprises','close'),
      (3,'^KQ11','KOSDAQ Composite','close'),(4,'399001.SZ','Shenzhen Component','close')]
policy=dict(universe=spec,start='2009-01-01',end_exclusive='2026-01-01',
 source='Yahoo Finance public chart endpoint; no challenge data in request',
 selection='One fixed economically complementary domestic market index per group; no target/score selection.',
 returns='Consecutive native sessions only; missing current/prior close invalid. No interpolation.',
 etf='TOPIX proxy uses adjusted closes for splits and distributions; remaining indices raw closing index levels.',
 sources=['https://nextfunds.jp/en/lineup/1306/','https://finance.yahoo.com/quote/%5EHSCE/',
          'https://tw.stock.yahoo.com/quote/%5EKQ11','https://ca.finance.yahoo.com/quote/399001.SZ/'])
(D/'policy.json').write_text(json.dumps(policy,indent=2)+'\n')
cal=np.load(W/'work/v38_calendar/calendars_corrected_2025.npz');manifest=[]
p1=int(datetime.datetime(2009,1,1,tzinfo=datetime.timezone.utc).timestamp());p2=int(datetime.datetime(2026,1,1,tzinfo=datetime.timezone.utc).timestamp())
for g,symbol,name,field in spec:
    rawpath=D/f'extra_g{g}_raw.json'
    url='https://query1.finance.yahoo.com/v8/finance/chart/'+urllib.parse.quote(symbol,safe='')+'?'+urllib.parse.urlencode(dict(period1=p1,period2=p2,interval='1d',events='history'))
    if not rawpath.exists():
        with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0','Accept':'application/json'}),timeout=30) as r:raw=r.read()
        q=json.loads(raw);assert q['chart']['error'] is None
        rawpath.write_bytes(raw)
    q=json.loads(rawpath.read_bytes())['chart']['result'][0]
    assert q['meta']['symbol']==symbol
    tz=ZoneInfo(q['meta']['exchangeTimezoneName'])
    days=[datetime.datetime.fromtimestamp(t,tz).date().isoformat() for t in q['timestamp']]
    vals=q['indicators']['adjclose'][0]['adjclose'] if field=='adjclose' else q['indicators']['quote'][0]['close']
    price=pd.Series(vals,index=np.array(days,dtype='datetime64[D]'),dtype=float)
    assert price.index.is_unique and price.index.is_monotonic_increasing
    native=cal['dates'][cal['open'][:,g-1]];native=native[(native>=np.datetime64('2009-01-01'))&(native<np.datetime64('2026-01-01'))]
    close=price.reindex(pd.Index(native));ret=close/close.shift(1)-1
    ret=ret.where(np.isfinite(close)&np.isfinite(close.shift(1)))
    out=pd.DataFrame(dict(date=native,close=close.to_numpy(),**{'return':ret.to_numpy()}))
    path=D/f'extra_g{g}_native.csv';out.to_csv(path,index=False)
    valid=out['return'].dropna();assert len(valid)>3000
    info=dict(group=g,symbol=symbol,name=name,field=field,source_url=url,rows=len(out),
      missing_close=int(out.close.isna().sum()),valid_returns=len(valid),first=str(out.date.min().date()),last=str(out.date.max().date()),
      max_abs_return=float(valid.abs().max()),raw_sha256=hashlib.sha256(rawpath.read_bytes()).hexdigest(),
      native_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    manifest.append(info);print(json.dumps(info),flush=True)
(D/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
