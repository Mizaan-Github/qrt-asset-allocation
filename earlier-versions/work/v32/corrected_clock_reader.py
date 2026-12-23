"""Fixed-parameter retraining after X-only two-day shifts in training chains.

No public labels, final targets or development labels enter fitting.
Original development bank and all original predictions remain unchanged.
"""
from compare_readers import *
import bayes_reader as br

def corrected_training_rows(rows):
    edges=json.load(open('work/v32_bayes/overlap_clock_edges.json'))
    changes=[e for e in edges if e['role']=='train' and e['sure'] and e['shift']!=1]
    positions={ci:{d:k for k,d in enumerate(chains[ci])} for ci in part['train']}
    result=[];details=[]
    for i,j,g,k,ci in rows:
        assert ci in part['train']
        pos=positions[ci]
        correction=sum(e['shift']-1 for e in changes if e['ci']==ci and e['g']==g and pos[i]<pos[e['j']]<=pos[j])
        # Any lag above 20 is unreadable; 21 represents the combined null state.
        actual=int(k+correction);new=min(actual,21)
        result.append([i,j,g,new,ci])
        if correction:details.append(dict(source=int(i),successor=int(j),group=int(g),chain=int(ci),old=int(k),actual=actual,training_label=new))
    return np.array(result,int),details

if __name__=='__main__':
    tr,details=corrected_training_rows(rows_for('train'))
    print('ACTIVE TRAIN',len(tr),'corrected paths',len(details),'changed labels',sum(r['old']!=r['training_label'] for r in details),flush=True)
    model=fit(tr)
    pickle.dump(dict(model=model,sd=sd,partition=part),open(OUT/'clock_corrected_active.pkl','wb'))
    data=br.load_inputs(include_dev_targets=False)
    brow,bdetails=corrected_training_rows(br.pairs(data,'train'))
    bayes=br.BayesianLagReader.fit(data,training_rows=brow.tolist())
    bayes.params['clock_correction']='X-only overlap shift, cosine > .95, margin > .2; TRAIN edges only; lags>20 pooled into null'
    bayes.save(OUT/'clock_corrected_bayes.json')
    json.dump(dict(active=details,bayes=bdetails,train_chain_ids=part['train']),open(OUT/'clock_training_corrections.json','w'),indent=2)
    B,trans=whitening();old=legacy_fit(B)
    make_predictions('dev',(B,trans,old,model,bayes),tag='_clock_corrected')
