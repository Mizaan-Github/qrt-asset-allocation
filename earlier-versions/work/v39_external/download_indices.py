"""Public index history only. Does not load or transmit challenge observations."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,urllib.request,urllib.parse,datetime,hashlib,time
from pathlib import Path
import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo
B=Path(__file__).resolve().parent;B.mkdir(exist_ok=True)
symbols=['^N225','^HSI','^KS11','000001.SS']
names=['Nikkei225','HangSeng','KOSPI','ShanghaiComposite']
start=int(datetime.datetime(2009,1,1,tzinfo=datetime.timezone.utc).timestamp())
end=int(datetime.datetime(2026,1,1,tzinfo=datetime.timezone.utc).timestamp())
policy=dict(symbols=symbols,names=names,range=['2009-01-01','2025-12-31'],provider='Yahoo Finance public chart endpoint',
 purpose='One domestic factor per group, fixed before TRAIN pseudo-target probe',
 return_rule='Close-to-close on consecutive native sessions only. No forward fill. Missing current or preceding native-session close => NaN.')
(B/'data_policy.json').write_text(json.dumps(policy,indent=2))
cal=np.load('work/v38_calendar/calendars_corrected_2025.npz');dates=cal['dates'];flags=cal['open'];frames=[];meta=[]
for g,(symbol,name) in enumerate(zip(symbols,names),1):
 query=urllib.parse.urlencode(dict(period1=start,period2=end,interval='1d',events='history'))
 url='https://query1.finance.yahoo.com/v8/finance/chart/'+urllib.parse.quote(symbol,safe='')+'?'+query
 p=B/(f'index_g{g}_raw.json')
 if not p.exists():
  req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0','Accept':'application/json'})
  with urllib.request.urlopen(req,timeout=30) as r:raw=r.read()
  parsed=json.loads(raw)
  assert parsed['chart']['error'] is None and len(parsed['chart']['result'])==1
  p.write_bytes(raw)
 else:parsed=json.loads(p.read_bytes())
 q=parsed['chart']['result'][0];zone=ZoneInfo(q['meta']['exchangeTimezoneName'])
 dd=[datetime.datetime.fromtimestamp(t,zone).date().isoformat() for t in q['timestamp']]
 prices=pd.Series(q['indicators']['quote'][0]['close'],index=pd.to_datetime(dd),dtype=float)
 assert prices.index.is_unique and prices.index.is_monotonic_increasing
 native=pd.DatetimeIndex(dates[flags[:,g-1]])
 close=prices.reindex(native)
 ret=close/close.shift(1)-1
 ret=ret.where(np.isfinite(close)&np.isfinite(close.shift(1)))
 frame=pd.DataFrame({'date':native,'close':close.to_numpy(),'return':ret.to_numpy()})
 frame=frame[(frame.date>='2009-01-01')&(frame.date<='2025-12-31')]
 frame.to_csv(B/f'index_g{g}_native.csv',index=False)
 frames.append(frame.set_index('date')['return'].rename(f'g{g}'))
 unexpected=prices[~prices.index.isin(native)]
 meta.append(dict(group=g,symbol=symbol,name=name,source_url=url,timezone=str(zone),
  raw_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),meta=q['meta'],n_prices=int(prices.notna().sum()),
  n_native=int(len(frame)),missing_native_prices=int(frame.close.isna().sum()),valid_returns=int(frame['return'].notna().sum()),
  unexpected_price_dates=[str(x.date()) for x in unexpected.index],downloaded_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
 print(name,'prices',int(prices.notna().sum()),'valid_returns',int(frame['return'].notna().sum()),'missing_native',int(frame.close.isna().sum()),flush=True)
out=pd.concat(frames,axis=1).sort_index();out.index.name='date';out.to_csv(B/'market_returns.csv')
(B/'data_manifest.json').write_text(json.dumps(dict(policy=policy,indices=meta,returns_sha256=hashlib.sha256((B/'market_returns.csv').read_bytes()).hexdigest()),indent=2))
