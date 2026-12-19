"""Fit a constant offset without labels on other dialogues. Run from repo root."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp

def fit(x,q):
    def loss(b):
        z=x+b
        return (logsumexp(z,1)-(q*z).sum(1)).mean(),(softmax(z,1)-q).mean(0)
    result=minimize(loss,np.zeros(x.shape[1]),jac=True,tol=1e-8)
    assert abs(result.jac).max()<1e-6
    return result.x

for ds in ('iemocap','meld'):
    a=np.load('../mm_probe_1218/'+ds+'.npz')
    y=a['y']
    doc=np.repeat(np.arange(len(a['lengths'])),a['lengths'])
    folds=np.random.default_rng(42).permutation(len(a['lengths']))[doc]%5
    data=np.load('../mm_boundary_private/'+ds+'.npz')
    base,full=data['confidence'],data['1']
    np.testing.assert_allclose(full[0],a['p'][3:],atol=3e-5)
    n=np.bincount(y)
    def score(pred):
        tp=np.bincount(y[y==pred],minlength=len(n))
        return 200*(tp*n/(n+np.bincount(pred,minlength=len(n)))).sum()/len(y)
    print(ds,'seed: control adjusted full | disagreement raw adjusted | adjusted minus control without history')
    rows=[]
    for k,seed in enumerate([0,1,42]):
        ans=[]
        for h in [0,1]:
            x=np.log(base[h,k].astype(float))
            q=full[h,k].astype(float)
            q/=q.sum(1,keepdims=True)
            z=x.copy()
            for f in range(5):
                train=folds!=f
                z[~train]+=fit(x[train],q[train])
            b,c,d=[v.argmax(1) for v in (x,z,q)]
            ans.extend([score(b),score(c),score(d),100*np.mean(b!=d),100*np.mean(c!=d)])
        rows.append(ans)
        print(seed,np.round(ans[:5],3),round(ans[6]-ans[5],3))
    print('mean full history then current only',np.round(np.mean(rows,0),3))
    for label,g in [('control',base),('full',full)]:
        preds=g[0].argmax(-1)
        print(label,'within-method seed disagreement %',np.round(100*(preds!=np.roll(preds,1,0)).mean(1),2))
    from scipy.stats import rankdata
    pairs=[(4,0),(4,2)] if ds=='iemocap' else [(2,0),(3,0),(5,0)]
    from itertools import combinations
    all_delta=[]
    for i,j in combinations(range(len(n)),2):
        mask=(y==i)|(y==j)
        pos=y[mask]==i
        def auc(g):
            odds=np.log(g[...,mask,i])-np.log(g[...,mask,j])
            ranks=rankdata(odds,axis=-1)
            return 100*(ranks[...,pos].mean(-1)-(pos.sum()+1)/2)/(~pos).sum()
        diff=auc(full)-auc(base)
        all_delta.append(diff)
        if (j,i) not in pairs:continue
        print(i,j,'AUC delta full / single',np.round(diff,3),'interaction mean',round(np.diff(-diff.mean(1))[0],3))
    print('all pairs macro delta by seed',np.round(np.mean(all_delta,0),3),'positive counts by seed', (np.array(all_delta)>0).sum(0))
