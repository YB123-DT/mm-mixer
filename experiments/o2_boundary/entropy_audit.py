"""Macro pairwise AUC, seed spread and leave-one-dialogue-out jackknife."""
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

private=Path('../mm_boundary_private')
for ds in ['iemocap','meld','f4']:
    ref=np.load('../mm_probe_1218/'+ds+'.npz')
    y=ref['y']
    lengths=ref['lengths']
    doc=np.repeat(np.arange(len(lengths)),lengths)
    def auc(group):
        assert np.all(group>0) and group.shape[1]==len(y)
        pairs=[]
        for i,j in combinations(range(group.shape[-1]),2):
            pos,neg=y==i,y==j
            n,m=pos.sum(),neg.sum()
            z=np.log(group[...,i].astype(float))-np.log(group[...,j].astype(float))
            estimates=[]
            for scores in z:
                a,b=scores[pos],scores[neg]
                h=np.sign(a[:,None]-b[None,:])*.5+.5
                total=h.sum()
                np.testing.assert_allclose(total,rankdata(np.r_[a,b])[:n].sum()-n*(n+1)/2)
                def bydoc(mask,weights=None):
                    return np.bincount(doc[mask],weights=weights,minlength=len(lengths))
                removed=bydoc(pos,h.sum(1))+bydoc(neg,h.sum(0))
                row,col=np.where(doc[pos,None]==doc[None,neg])
                removed-=np.bincount(doc[pos][row],weights=h[row,col],minlength=len(lengths))
                denom=(n-bydoc(pos))*(m-bydoc(neg))
                assert denom.min()>0
                estimates.append(np.r_[total/(n*m),(total-removed)/denom])
            pairs.append(estimates)
        return 100*np.array(pairs)
    def report(name,a,b):
        d=a-b
        vals=d[:,:,0]
        jack=d[:,:,1:].mean((0,1))
        err=np.sqrt((len(jack)-1)*jack.var())
        print(ds,name,'delta',np.round(vals.mean(0),3),'positive pairs',(vals>0).sum(0),'of',len(vals))
        print('mean, approx 95% dialogue jackknife',np.round(vals.mean()+err*np.array([0,-1.96,1.96]),3))
        x,z=[g[:,:,0].mean(0) for g in (a,b)]
        print('arm means, seed SD, minimum across 9 cross-seed contrasts',np.round([x.mean(),z.mean(),x.std(ddof=1),z.std(ddof=1),x.min()-z.max()],3))
    if ds!='f4':
        raw=np.load(private/(ds+'.npz'))
        report('full-grouped',auc(raw['1'][0]),auc(raw['confidence'][0]))
    data=np.load(private/(ds+'_entropy.npz'))
    k4=auc(data['K4'])
    for mode in ('K7','K5'):
        if mode in data:
            report('K4-'+mode,k4,auc(data[mode]))
