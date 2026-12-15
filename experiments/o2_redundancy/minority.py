"""Check whether the outlying teacher can arbitrate real two-to-one votes."""
import csv
import numpy as np
from measure import DATA, SEEDS, scores, interval

def check(ds,split):
    files=[np.load(f'{ds}_{s}_{split}.npz') for s in SEEDS]
    y=files[0]['y']
    p=np.stack([x['p'] for x in files],1).astype(float)
    p/=p.sum(-1,keepdims=True)
    _,_,sim,w,weak=scores(p)
    pred=p[:,:,0].argmax(-1)
    i=np.arange(len(y))
    matches=(pred[:,:,None]==pred[:,None,:]).sum(2)
    split_vote=(matches.max(1)==2)&~weak
    minority=matches.argmin(1)
    majority=matches.argmax(1)
    outlier=sim.sum(2).argmin(1)
    choose=(outlier==minority)
    min_good=pred[i,minority]==y
    maj_good=pred[i,majority]==y
    q=p[:,:,0].mean(1)
    base=q.argmax(1)==y
    picked=pred[i,outlier]==y
    for label,mask in [('all',split_vote),('unique_minority',split_vote&choose),
                       ('other',split_vote&~choose)]:
        gain=picked.astype(float)-base.astype(float)
        lo,hi=interval(gain,mask,files[0]['lengths'].tolist())
        yield dict(dataset=ds,split=split,group=label,n=int(mask.sum()),
                   minority_correct=min_good[mask].sum(),majority_correct=maj_good[mask].sum(),
                   mean_correct=base[mask].sum(),outlier_correct=picked[mask].sum(),
                   gain_lo=lo,gain_hi=hi)

if __name__=='__main__':
    rows=[row for d in DATA for part in ('test','train') for row in check(d,part)]
    with open('minority.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
