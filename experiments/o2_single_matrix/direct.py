"""Compare slot perturbation to entropy-matched scalar temperature without fitting a predictor."""
import numpy as np
from scipy.special import softmax
for ds in ['iemocap','meld']:
    for k in [0,1,42,43,44]:
        d=np.load(ds+str(k)+'.local.npz')
        p=d['p']
        s=d['extra'][:,:3*p.shape[1]].reshape(len(p),3,-1)
        noise=s-s.mean(1,keepdims=True)
        def error(q):return np.square(q-d['mu']).sum()
        # Unit perturbation preserves the mean logit. Temperature matches mean entropy.
        q=softmax(np.log(p[:,None].clip(1e-30))+noise,axis=-1).mean(1)
        def entropy(r):return -(r*np.log(r.clip(1e-30))).sum(1)
        lo,hi=.05,20.
        for _ in range(30):
            t=(lo+hi)/2
            r=softmax(np.log(p.clip(1e-30))/t,axis=-1)
            if entropy(r).mean()<entropy(q).mean():lo=t
            else:hi=t
        assert abs(entropy(r).mean()-entropy(q).mean())<1e-6
        print(ds,k,'relative reduction vs raw, slot and temperature',round(1-error(q)/error(p),4),round(1-error(r)/error(p),4))
