"""Assess competitor matching within strata by exact enumeration of ordered pairs."""
import numpy as np
from pathlib import Path
exec(Path('experiments/o2_view_quality/score.py').read_text().split('def score(ds)')[0])
root=Path('../mm_probe_1218')
for ds in ['iemocap','meld','f4']:
 a=np.load(root/(ds+'.npz'))
 y,l,p=a['y'],a['lengths'],a['p']
 s=np.load(root/(ds+'_single.npy'))
 doc=np.repeat(np.arange(len(l)),l)
 valid=np.arange(len(y))!=np.repeat(np.r_[0,l.cumsum()[:-1]],l)
 np.testing.assert_allclose(p[:,~valid],s[:,~valid],atol=3e-5)
 mask=np.eye(p.shape[-1])[y]
 q=p[:3].mean(0)
 u=s[:3].mean(0)
 j=(q-mask).argmax(-1)
 prev=(u-mask).argmax(-1)
 tests={}
 if ds=='iemocap':
    ref=np.load(private/'iemocap.npz')
    np.testing.assert_array_equal(ref['y'],y)
    np.testing.assert_allclose(ref['tav'],p[2],atol=2e-6)
    votes=iem(ref['ids'],y)*(1-mask)
    tests['human']=((votes>0).astype(float),valid&(votes.sum(1)>0))
 if ds=='f4':
    votes=np.load(root/'private_votes.npy')*(1-mask)
    tests['human']=((votes>0).astype(float),valid&(votes.sum(1)>0))
 # CE includes teacher self-comparison and is descriptive only.
 for key,idx in [('KD',slice(3,6)),('CE',slice(0,3))]:
    tests[key]=(np.eye(p.shape[-1])[(p[idx]-mask).argmax(-1)].mean(0),valid)
 rng=np.random.default_rng(42)
 W=rng.multinomial(len(l),np.ones(len(l))/len(l),3000)
 print(ds)
 for name,(score,eligible) in tests.items():
    for both in [False,True]:
        m=eligible.copy()
        if both:m&=(q.argmax(1)==y)&(u.argmax(1)==y)
        i=np.flatnonzero(m)
        k=y[i]*100+prev[i]
        # Exclude within-dialogue donors. Keep identical competitors as valid null draws.
        b,c=np.where((k[:,None]==k)&(doc[i,None]!=doc[i]))
        b,c=i[b],i[c]
        hit=score[b,j[b]];swap=score[b,j[c]]
        def total(x):
            return np.bincount(doc[b]*len(l)+doc[c],weights=x,minlength=len(l)**2).reshape(len(l),len(l))
        def boot(x):
            return ((W@total(x))*W).sum(1)
        ci=np.percentile(boot(hit-swap)/boot(np.ones(len(b))),[2.5,97.5])
        print(name,both,len(np.unique(b)),len(b),np.round(100*np.r_[hit.mean(),swap.mean(),(hit-swap).mean(),ci],2))
        if name!='human':continue
        # Transfer the donor's history-induced log odds to the recipient's own current-turn distribution.
        logu=np.log(u.clip(1e-30))
        change=np.log(q.clip(1e-30))-logu
        transferred=(logu[b]+change[c]-1e4*mask[b]).argmax(1)
        np.testing.assert_array_equal((logu+change-1e4*mask).argmax(1),j)
        transfer=score[b,transferred]
        tv=np.abs(u[b]-u[c]).sum(1)/2
        for radius in [1,.1,.05]:
            use=tv<=radius
            den=boot(use)
            assert den.min()>0
            delta=(hit-transfer)*use
            print('update',radius,use.sum(),len(np.unique(b[use])),np.round(100*np.r_[hit[use].mean(),transfer[use].mean(),delta.sum()/use.sum(),np.percentile(boot(delta)/den,[2.5,97.5])],2))
            base=score[b,prev[b]]
            orig=score[b,j[b]]
            other=score[b,j[c]]
            def interval(z):
                return np.round(100*np.r_[z[use].mean(),np.percentile(boot(z*use)/den,[2.5,97.5])],2)
            print('vs unchanged',interval(orig-base),'vs swapped identity',interval(orig-other))
