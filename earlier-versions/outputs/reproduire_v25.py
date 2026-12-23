"""Recreate v25 from the original QRT datasets, the v24 CSV and saved model.
Usage: python reproduire_v25.py --data-dir /path/to/data
Requires numpy, pandas and lightgbm. Keep the model, details JSON and v24 CSV
in the same directory as this script.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.modules['matplotlib']=None
import lightgbm as lgb

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--data-dir',type=Path,required=True);parser.add_argument('--output',type=Path);args=parser.parse_args();root=Path(__file__).resolve().parent
 tr=pd.read_csv(args.data_dir/'X_train_9xQjqvZ.csv',usecols=['TS','ALLOCATION','RET_1']);te=pd.read_csv(args.data_dir/'X_test_1zTtEnD.csv');alloc=sorted(tr.ALLOCATION.unique());dates=sorted(te.TS.unique());pos={d:k for k,d in enumerate(dates)}
 tp=tr.pivot(index='TS',columns='ALLOCATION',values='RET_1').reindex(columns=alloc).sort_index().to_numpy(dtype='float32');sd=np.nanstd(tp,axis=0)
 cols=[f'RET_{k}' for k in range(1,21)]+[f'SIGNED_VOLUME_{k}' for k in range(1,21)]+['MEDIAN_DAILY_TURNOVER','GROUP'];idx=pd.MultiIndex.from_product([dates,alloc],names=['TS','ALLOCATION']);panel=te.set_index(['TS','ALLOCATION']).reindex(idx);A=panel[cols].to_numpy(dtype='float32').reshape(len(dates),len(alloc),42);rid=panel.ROW_ID.to_numpy().reshape(len(dates),len(alloc));G=np.nanmedian(A[:,:,41],axis=0).astype(int);Rn=A[:,:,:20]/sd[None,:,None]
 def feature(i,j,g):
  mask=(G==g)&np.isfinite(A[i,:,0])&np.isfinite(A[j,:,0]);x=Rn[i,mask,:5];y=Rn[j,mask,14:20];n=mask.sum()
  if n<20:return None
  def corr(x,y):
   x=np.nan_to_num(x);y=np.nan_to_num(y);x=(x-x.mean(0))/(x.std(0)+1e-9);y=(y-y.mean(0))/(y.std(0)+1e-9);return x.T@y/len(x)
  rr=corr(x,y);vv=corr(A[i,mask,21:25],A[j,mask,34:40]);u=np.log(A[i,mask,40]+1e-9);v=np.log(A[j,mask,40]+1e-9)
  return np.nan_to_num(np.r_[rr.ravel(),vv.ravel(),np.nanmean(u),np.nanmean(v),np.nanstd(u-v),g,n/70]).astype('float32')
 model=lgb.Booster(model_file=str(root/'qrt_group_lag_model.txt'));details=json.loads((root/'qrt_v25_details.json').read_text());sub=pd.read_csv(root/'submission_qrt_v24.csv');out=sub.set_index('ROW_ID').prediction.copy()
 for d in details:
  i=pos[d['date']];j=pos[d['successor']];g=d['group'];f=feature(i,j,g)
  if f is None:continue
  p=model.predict(f[None],num_threads=1)[0];assert np.allclose(p,d['p'],rtol=1e-5,atol=1e-6)
  mask=(G==g)&np.isfinite(rid[i])&np.isfinite(A[j,:,0]);aa=np.where(mask)[0];v=Rn[j,aa,14:20];pred=(np.nan_to_num(np.tanh(5*v))@p>0).astype(int);out.loc[rid[i,aa].astype(int)]=pred
 sub.prediction=sub.ROW_ID.map(out).astype(int);sample=pd.read_csv(args.data_dir/'sample_submission_SpGVFuH.csv');assert len(sub)==31870 and sub.ROW_ID.equals(sample.ROW_ID) and sub.ROW_ID.is_unique;assert not sub.isna().any().any() and set(sub.prediction)=={0,1};dest=args.output or root/'submission_qrt_v25_groupes.csv';sub.to_csv(dest,index=False);print(dest,len(sub),'rows',int(sub.prediction.sum()),'positive predictions')
if __name__=='__main__':main()
