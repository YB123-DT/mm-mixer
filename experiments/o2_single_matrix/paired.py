"""Paired dialogue bootstrap on fixed peak predictions at biggpu."""
import json
from pathlib import Path
import numpy as np
for ds in ['iemocap','meld']:
 a=np.load('../O2_Diagnostic_1218/'+ds+'.npz')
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
 def group(k):
    rows=[]
    for seed in [0,1,42]:
        path=Path(ds)/str(k)/str(seed)
        if k==0:path=Path('../O2_CountPure1219')/ds/'1'/str(seed)
        if k=='mean3':path=Path('../O2_KDHigh_20261213')/ds/'T1_A1'
        d=json.loads((path/f'runs/{ds}_O2_seed{seed}/best_test_predictions.json').read_text())
        np.testing.assert_array_equal(d['labels'],y)
        z=score(d['predictions'])
        assert abs(z[0]-100*d['weighted_f1'])<1e-6
        rows.append(z)
    return np.mean(rows,axis=0)
 base=group('mean3')
 singles=[group(k) for k in (0,1,42,43,44)]
 for name,ref in zip(['matched','excluding1','best_observed'],[np.mean(singles[:3],0),np.mean(singles[:3:2],0),max(singles,key=lambda x:x[0])]):
    delta=base-ref
    print(ds,name,np.round(np.r_[delta[0],np.percentile(delta[1:],[2.5,97.5])],3))
