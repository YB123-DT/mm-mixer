"""Run locally on private predictions copied into ../mm_counts_private."""
import json
from pathlib import Path
import numpy as np
for ds in ['iemocap','meld']:
 a=np.load('../mm_probe_1218/'+ds+'.npz')
 y,l=a['y'],a['lengths']
 doc=np.repeat(np.arange(len(l)),l)
 w=np.random.default_rng(42).multinomial(len(l),np.ones(len(l))/len(l),3000)
 def score(pred):
    n=int(y.max()+1)
    cm=np.zeros((len(l),n,n))
    np.add.at(cm,(doc,y,pred),1)
    ct=np.vstack([np.ones(len(l)),w])@cm.reshape(len(l),-1)
    ct=ct.reshape(-1,n,n)
    t=ct.sum(2)
    return 100*(2*t*np.diagonal(ct,axis1=1,axis2=2)/(t+ct.sum(1)).clip(1)).sum(1)/t.sum(1)
 base=np.mean([score(p.argmax(1)) for p in a['p'][3:]],axis=0)
 for mode in ['1','2','4','5','stop','class','confidence']:
    rows=[]
    for seed in [0,1,42]:
        f=Path('../mm_counts_private')/f'{ds}_{mode}_{seed}.json'
        if not f.exists():continue
        d=json.loads(f.read_text())
        np.testing.assert_array_equal(d['labels'],y)
        z=score(d['predictions'])
        assert abs(z[0]-100*d['weighted_f1'])<1e-6
        rows.append(z)
    if len(rows)==3:
        delta=base-np.mean(rows,axis=0)
        print(ds,mode,'three minus intervention',np.round(np.r_[delta[0],np.percentile(delta[1:],[2.5,97.5])],3))
