"""Development check against fixed-lag readers; not an exact v31 retraining."""
from compare_readers import *

if __name__=='__main__':
    B,trans=whitening();old=legacy_fit(B)
    bayes=BayesianLagReader.load(OUT/'clock_corrected_bayes.json')
    bank=json.load(open('work/v32_validation/dev/all_pairs.json'))
    candidate=np.load(OUT/'dev_clock_corrected_legacy_bayes_predictions.npz')['all_pairs']
    hard={n:np.zeros_like(candidate) for n in ['legacy_hard','bayes_hard','blend_hard']}
    records=[]
    for k,row in enumerate(bank):
        i,j,ci=row['source'],row['successor'],row['chain']
        for name in hard:hard[name][k]=np.nan_to_num(Rn[i,:,0])
        for g in range(1,5):
            m=(G==g)&M[i]&M[j]
            if m.sum()<20:continue
            pl=legacy_probability(i,j,g,old,B)[:8];pl/=pl.sum()
            pb=bayes.predict_proba(i,j,g)[:8];pb/=pb.sum()
            for name,p in zip(hard,[pl,pb,.5*pl+.5*pb]):
                hard[name][k,m]=Rn[j,m,12+int(p.argmax())]
        y=A[i,:,42]>0;m=M[i]&np.isfinite(A[i,:,42])
        records.append([ci,int(m.sum()),*[int(((hard[n][k,m]>0)==y[m]).sum()) for n in hard],int(((candidate[k,m]>0)==y[m]).sum())])
    r=np.array(records)
    for name,values in hard.items():np.savez(OUT/f'dev_clock_{name}.npz',all_pairs=values)
    report=dict(order=[*hard,'blend_soft'],n=int(r[:,1].sum()),accuracy=(r[:,2:].sum(0)/r[:,1].sum()).tolist(),by_chain={str(ci):(q[:,2:].sum(0)/q[:,1].sum()).tolist() for ci in np.unique(r[:,0]) for q in [r[r[:,0]==ci]]})
    json.dump(report,open(OUT/'hard_reference_check.json','w'),indent=2)
    print(json.dumps(report,indent=2),flush=True)
