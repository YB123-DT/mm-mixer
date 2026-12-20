"""Compare chronological and randomly permuted pre-final snapshots, preserving all values."""
from screen import get,np,softmax,GroupKFold,roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
for ds in ('iemocap','meld','f4'):
    z,y,g,b=get(ds)
    gold=np.eye(z.shape[-1])[y]
    p=softmax(z,-1)
    r=softmax(np.where(gold,-np.inf,z),-1)
    top=r.argmax(-1)
    for k,s in enumerate([0,1,42]):
        a=top[k,-1]
        i=np.arange(len(y))
        u=r[k,:-1][:,i,a].T
        flags=(top[k,:-1]==a).T
        final=np.c_[gold,np.eye(z.shape[-1])[a],p[k,-1],r[k,-1],r[k,-1,i,a],p[k,-1,i,y],z[k,-1]-z[k,-1].mean(1,keepdims=True)]
        avg=np.c_[final,p[k,:-1].mean(0),r[k,:-1].mean(0),u.mean(1)]
        bag=np.c_[avg,np.sort(u,1),flags.mean(1)]
        def ordered(t):
            v=np.take_along_axis(flags,t,1)
            return np.c_[bag,np.take_along_axis(u,t,1),v,(v[:,1:]!=v[:,:-1]).sum(1)]
        rng=np.random.default_rng(42)
        feats=[final,avg,bag,ordered(np.tile(np.arange(4),(len(y),1)))]+[ordered(rng.random(u.shape).argsort(1)) for _ in range(3)]
        for name in (['both','human'] if b else ['both']):
            if name=='human':
                h=b['h'].numpy()
                valid=b['valid'].numpy().astype(bool)&((h*(1-gold)).sum(1)>0)
                t=h[i,a]>0
            else:
                valid=np.ones(len(y),bool)
                t=(np.delete(top[:,-1],k,axis=0)==a).all(0)
            pred=np.zeros((len(feats),len(y)))
            for tr,te in GroupKFold(5).split(y,groups=g):
                tr=tr[valid[tr]]
                for j,x in enumerate(feats):
                    m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500))
                    pred[j,te]=m.fit(x[tr],t[tr]).predict_proba(x[te])[:,1]
            auc=[roc_auc_score(t[valid],v[valid]) for v in pred]
            print(ds,s,name,*np.round(auc[:4]+[np.mean(auc[4:])],6),flush=True)
