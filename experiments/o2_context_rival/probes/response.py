"""Post-hoc error probes on archived outputs; no model tuning."""
import numpy as np
from pathlib import Path
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata
def auc(y,z):
 n=y.sum()
 return (rankdata(z)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
def features(x):
 a=np.sort(x,axis=-1)
 return [a[..., -1],a[..., -1]-a[..., -2],-(x*np.log(x.clip(1e-15))).sum(-1)]
def gap(x):return np.abs(x).sum(-1)/2
def fit(cols):
 X=np.stack([np.broadcast_to(c,err.shape) for c in cols],-1)[mask]
 y=err[mask]
 pred=np.empty(len(y))
 for fold in range(5):
    val=folds[docs]==fold
    a=X[~val];mu=a.mean(0);sd=a.std(0).clip(.00001)
    Z=np.c_[np.ones(len(X)),(X-mu)/sd]
    z=Z[~val];t=y[~val].astype(float)
    def obj(w):
        u=z@w
        return np.logaddexp(0,u).sum()-t@u+0.5*w[1:]@w[1:],z.T@(expit(u)-t)+np.r_[0,w[1:]]
    res=minimize(obj,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':500})
    assert res.success
    pred[val]=expit(Z[val]@res.x)
 return pred
for ds in ('iemocap','meld','f4'):
 a=np.load(Path('../mm_probe_1218')/(ds+'.npz'))
 p,s,y,l=[a[k] for k in ['p','s','y','lengths']]
 p=p.astype(float)
 single=np.load(Path('../mm_probe_1218')/(ds+'_single.npy')).astype(float)
 doc=np.repeat(np.arange(len(l)),l)
 valid=np.ones(len(y),bool);valid[np.r_[0,l.cumsum()[:-1]]]=False
 q=p[:3].mean(0);u=p[3:];x=single[:3].mean(0);v=single[3:]
 cls=u.argmax(-1)
 agree=cls==q.argmax(-1)
 err=cls!=y
 tv=gap(u-q)
 delta=(u-v)-(q-x)
 dg=gap(delta)
 flip=v.argmax(-1)!=x.argmax(-1)
 def at(z):return np.take_along_axis(np.broadcast_to(z,u.shape),cls[...,None],axis=-1)[...,0]
 g=at(delta)
 print(ds)
 folds=np.random.default_rng(42).permutation(len(l))%5
 last={};prev=[]
 for i in range(len(y)):
    key=(doc[i],s[i]);prev.append(last.get(key,-1));last[key]=i
 prev=np.array(prev)
 prior=q[prev].argmax(1)
 for name,mask in [('all',np.broadcast_to(valid,agree.shape)),('agree',valid&agree),('repeat',(cls==prior)&(prev>=0)),('close',valid&agree&(tv<=.05))]:
    docs=np.broadcast_to(doc,err.shape)[mask]
    truth=err[mask]
    print(name,mask.sum(),truth.sum(),'fullTV responseGap singleDisagree% signedTopDelta_pp seedDelta',np.round([tv[mask].mean(),dg[mask].mean(),100*flip[mask].mean(),100*g[mask].mean(),*[100*t[m].mean() for t,m in zip(g,mask)]],4))
    if name=='close':continue
    base=features(u)+features(q)+[tv,agree,at(q),gap(p[:3]-q).mean(0)]+list(np.moveaxis(np.eye(q.shape[-1])[cls],-1,0))
    if name=='repeat':base.extend(features(q[prev]))
    branch=[gap(u-v),at(u-v),cls==v.argmax(-1)]+features(v)
    extra=[dg,g,flip,gap(q-x),at(q-x)]+features(x)
    pred=[fit(cols) for cols in (base,base+branch,base+branch+extra)]
    print('gap alone, base, +student, +teacher AUROC',np.round([auc(truth,dg[mask]),*[auc(truth,z) for z in pred]],5))
    w=np.random.default_rng(42).multinomial(len(l),np.ones(len(l))/len(l),3000)
    for i,j in [(0,2),(1,2)]:
        b=(truth-pred[i])**2-(truth-pred[j])**2
        ci=np.percentile((w@np.bincount(docs,b,minlength=len(l)))/(w@np.bincount(docs,minlength=len(l))),[2.5,97.5])
        print('Brier gain',i,j,np.round([b.mean(),*ci],6))
 # Symmetric reference directions. Contrast teacher and student pools.
 hist=p-single
 avg=hist[3:].mean(0)-hist[:3].mean(0)
 for label,axis in [('teacher',q.argmax(1)),('student',u.mean(0).argmax(1)),('gold',y),('previous',y[prev])]:
    m=valid if label!='previous' else ((prev>=0)&(y[prev]!=y))
    z=avg[np.arange(len(y)),axis]
    print(label,'pp mean and by seed',np.round(100*np.r_[z[m].mean(),(hist[3:]-hist[:3])[:,m,axis[m]].mean(1)],3))
 print('mean individual history TV CE & KD',gap(hist)[:,valid].mean(1).round(4))
