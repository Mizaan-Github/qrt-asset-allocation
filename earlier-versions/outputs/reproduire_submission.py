"""Recreate submission_qrt_v24.csv from the supplied QRT CSVs and saved model.
Usage: python reproduire_submission.py --data-dir /path/to/data
Dependencies: numpy, pandas, lightgbm.
The data directory must also contain submission_qrt_v16.csv (fallback predictions).
"""
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.modules['matplotlib']=None
import lightgbm as lgb

def main():
 p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output',type=Path);args=p.parse_args();root=Path(__file__).resolve().parent
 ret=[f'RET_{k}' for k in range(1,21)];vol=[f'SIGNED_VOLUME_{k}' for k in range(1,21)]
 tr=pd.read_csv(args.data_dir/'X_train_9xQjqvZ.csv',usecols=['TS','ALLOCATION','RET_1']);te=pd.read_csv(args.data_dir/'X_test_1zTtEnD.csv');alloc=sorted(tr.ALLOCATION.unique());dates=sorted(te.TS.unique());pos={d:k for k,d in enumerate(dates)}
 trp=tr.pivot(index='TS',columns='ALLOCATION',values='RET_1').reindex(columns=alloc).sort_index().to_numpy(dtype='float32');sd=np.nanstd(trp,axis=0)
 idx=pd.MultiIndex.from_product([dates,alloc],names=['TS','ALLOCATION']);panel=te.set_index(['TS','ALLOCATION']).reindex(idx)
 A=panel[ret+vol+['MEDIAN_DAILY_TURNOVER','GROUP']].to_numpy(dtype='float32').reshape(len(dates),len(alloc),42);rid=panel.ROW_ID.to_numpy().reshape(len(dates),len(alloc))
 def features(i,j,a,s):
  u=A[i,a];v=A[j,a];sc=sd[a,None];ur=np.clip(np.nan_to_num(u[:,:20]/sc),-10,10);vr=np.clip(np.nan_to_num(v[:,:20]/sc),-10,10);leak=vr[np.arange(len(vr)),s-1]
  base=np.column_stack([leak,vr.mean(1),ur.mean(1),vr.std(1),ur.std(1),np.nan_to_num(np.log(u[:,40]+1e-8)),np.nan_to_num(np.log(v[:,40]+1e-8)),s]);raw=v[:,:20]/sc;leads=np.column_stack([raw[np.arange(len(raw)),s-1-k] for k in range(1,18)])
  return np.clip(np.nan_to_num(np.column_stack([base,u[:,:20]/sc,leads])),-10,20).astype('float32')
 model=lgb.Booster(model_file=str(root/'qrt_reader_model.txt'));meta=json.loads((root/'validation_qrt_v24.json').read_text());sub=pd.read_csv(args.data_dir/'submission_qrt_v16.csv');result=sub.set_index('ROW_ID').prediction.copy()
 for m in meta['changes']:
  i=pos[m['date']];j=pos[m['successor']];s=m['lag'];a=np.where(np.isfinite(rid[i])&np.isfinite(A[j,:,s-1]))[0];f=features(np.full(len(a),i),np.full(len(a),j),a,np.full(len(a),s));result.loc[rid[i,a].astype(int)]=(model.predict(f,num_threads=1)>.5).astype(int)
 sub.prediction=sub.ROW_ID.map(result).astype(int);sample=pd.read_csv(args.data_dir/'sample_submission_SpGVFuH.csv');assert sub.ROW_ID.equals(sample.ROW_ID);assert sub.ROW_ID.is_unique and not sub.isna().any().any() and set(sub.prediction)<={0,1}
 out=args.output or root/'submission_qrt_v24.csv';sub.to_csv(out,index=False);print(str(out),len(sub),'rows',int(sub.prediction.sum()),'positive predictions')
if __name__=='__main__':main()
