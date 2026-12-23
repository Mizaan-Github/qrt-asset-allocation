"""Emit the single frozen v32 comparison without accessing any final target."""
from compare_readers import *

if __name__=='__main__':
    B,trans=whitening();old=legacy_fit(B)
    bayes=BayesianLagReader.load(OUT/'clock_corrected_bayes.json')
    bank=json.load(open('work/v32_validation/final/all_pairs.json'))
    reference=np.zeros((len(bank),278));candidate=np.zeros_like(reference)
    for k,row in enumerate(bank):
        i,j=row['source'],row['successor']
        assert row['chain'] in part['final']
        reference[k]=np.nan_to_num(Rn[i,:,0]);candidate[k]=reference[k]
        for g in range(1,5):
            m=(G==g)&M[i]&M[j]
            if m.sum()<20:continue
            pl=legacy_probability(i,j,g,old,B)[:8];pl/=pl.sum()
            pb=bayes.predict_proba(i,j,g)[:8];pb/=pb.sum()
            reference[k,m]=Rn[j,m,12+int(pl.argmax())]
            candidate[k,m]=np.tanh(5*Rn[j,m,12:20])@(.5*pl+.5*pb)
    np.savez(OUT/'frozen_final_reference.npz',all_pairs=reference)
    np.savez(OUT/'frozen_final_candidate.npz',all_pairs=candidate)
    print('Final prediction files generated; no final target selected or scored.',flush=True)
