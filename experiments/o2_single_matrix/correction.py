"""Out-of-domain and out-of-teacher tests of classwise residual transfer."""
import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score

seeds=[0,1,42,43,44]
def load(ds,s):
    d=np.load(ds+str(s)+'.local.npz')
    p=d['p']
    n,c=p.shape
    y=d['base'][:,c:2*c].astype(bool)
    assert (y.sum(1)==1).all()
    slots=d['extra'][:,:3*c].reshape(n,3,c)
    a=slots-slots.mean(2,keepdims=True)
    rel=a-(a*y[:,None]).sum(2,keepdims=True)
    rank=(-p).argsort().argsort()
    def broad(x):return np.broadcast_to(x[:,None],p.shape)
    z=[p,rank,broad(p.max(1)),broad(d['base'][:,-5]),broad(p.max(1)-np.sort(p)[:,-2])]
    label=z+[y,broad(p[y])]
    extra=label+list(a.transpose(1,0,2))+list(rel.transpose(1,0,2))+[rel.std(1)]
    return p,y,d['mu'],d['doc'],[np.stack(x,-1) for x in (z,label,extra)]

def fit(src,ref,tr,test,te):
    p,y,_,_,xs=src
    q=test[0][te]
    log=lambda a:np.log(a.clip(1e-30))
    def risk(t):return np.square(softmax(log(p[tr])/t,axis=1)-ref[tr]).sum()
    t=minimize_scalar(risk,bounds=(.15,6),method='bounded').x
    out=[softmax(log(q)/t,axis=1)]
    for x,v in zip(xs,test[-1]):
        model=ExtraTreesRegressor(n_estimators=16,min_samples_leaf=60,max_features=1.,random_state=42,n_jobs=2)
        model.fit(x[tr].reshape(-1,x.shape[-1]),(ref[tr]-p[tr]).ravel())
        r=(q+model.predict(v[te].reshape(-1,v.shape[-1])).reshape(q.shape)).clip(1e-12)
        out.append(r/r.sum(1,keepdims=True))
    return np.stack(out)

def score(test,ans):
    p,y,mu,_,_=test
    rival=np.eye(p.shape[1],dtype=bool)[np.where(y,-1,p).argmax(1)]
    def direction(m):
        delta=(mu-p)[m]
        keep=abs(delta)>=.01
        return [balanced_accuracy_score(delta[keep]>0,(z-p)[m][keep]>0) for z in ans]
    err=lambda a:np.square(a-mu).sum((-1,-2))
    return np.stack([1-err(ans)/err(p),direction(y),direction(rival)],1)

data=[[load(ds,s) for s in seeds] for ds in ['iemocap','meld']]
if __name__=="__main__":
    for mode in ['cross','within']:
     for j,ds in enumerate(['iemocap','meld']):
        rows=[]
        for k,test in enumerate(data[j]):
            p,y,mu,doc,_=test
            ans=np.empty((4,*p.shape))
            src=data[1-j if mode=='cross' else j][(k+1)%5]
            if mode=='cross':
                ans=fit(src,src[2],np.arange(len(src[0])),test,np.arange(len(p)))
            else:
                assert np.array_equal(src[3],doc) and np.array_equal(src[1],y)
                ref=(src[2]*4-p)/3
                for tr,te in GroupKFold(3).split(p,groups=doc):
                    ans[:,te]=fit(src,ref,tr,test,te)
            assert np.isfinite(ans).all() and np.allclose(ans.sum(2),1)
            rows.append(score(test,ans))
            print(mode,ds,seeds[k],np.round(rows[-1].T.flatten(),4),flush=True)
        print(mode,ds,'mean',np.round(np.mean(rows,0),4),flush=True)
