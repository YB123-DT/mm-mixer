"""No-fit covariance screen on archived training probabilities and slot logits."""
import numpy as np
from scipy.stats import spearmanr
from scipy.special import softmax

def cov(x):
    u=x-x.mean(1,keepdims=True)
    return u.transpose(0,2,1)@u/(x.shape[1]-1)

def score(a,b):
    tr=lambda x:x.trace(axis1=1,axis2=2)
    norm=lambda x:np.linalg.norm(x,axis=(1,2))
    cosine=(a*b).sum((1,2))/(norm(a)*norm(b)).clip(1e-30)
    i,j=np.triu_indices(a.shape[-1],1)
    pair=lambda x:(x[:,i,i]+x[:,j,j]-2*x[:,i,j]).argmax(1)
    hit=pair(a)==pair(b)
    high=tr(b)>=np.quantile(tr(b),.8)
    return np.array([spearmanr(tr(a),tr(b)).statistic,cosine.mean(),hit.mean(),cosine[high].mean(),hit[high].mean()])

for ds in ['iemocap','meld']:
    data=[np.load(ds+str(s)+'.local.npz') for s in [0,1,42,43,44]]
    ps=np.stack([d['p'] for d in data],1)
    rows=[]
    for k,d in enumerate(data):
        p=d['p']
        c=p.shape[1]
        h=d['extra'][:,:3*c].reshape(len(p),3,c)
        rest=np.delete(ps,k,axis=1)
        np.testing.assert_allclose(rest.mean(1),d['mu'],atol=1e-7)
        truth=cov(rest)
        J=np.eye(c)*p[:,:,None]-p[:,:,None]*p[:,None,:]
        S=cov(h)
        rng=np.random.default_rng(42)
        shuffled=S[rng.permutation(len(p))]
        sigma=J@S@J
        exact=cov(softmax(np.log(p[:,None].clip(1e-30))+h-h.mean(1,keepdims=True),axis=-1))
        estimates={'prob':J,'iso':J@J,'shuffle':J@shuffled@J,'slot':sigma,'exact':exact}
        for weight in [.05,.1,.25,.5]:
            unit=lambda x:x/np.linalg.norm(x,axis=(1,2),keepdims=True).clip(1e-30)
            estimates[str(weight)]=(1-weight)*J+weight*np.linalg.norm(J,axis=(1,2),keepdims=True)*unit(sigma)
        row=np.stack([score(v,truth) for v in estimates.values()])
        rows.append(row)
        print(ds,[0,1,42,43,44][k],'slot-prob',np.round(row[3]-row[0],4),'slot-iso',np.round(row[3]-row[1],4))
    for name,r in zip(estimates,np.mean(rows,0)):
        print(ds,name,r.round(4))
