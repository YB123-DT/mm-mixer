"""Counterexample H. Read archived private predictions only."""
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.special import xlogy,expit
from scipy.optimize import minimize
from scipy.stats import rankdata
def H(x):return -xlogy(x,x).sum(-1)
def auc(y,z):
    n=y.sum()
    return ((rankdata(z)-.5)*y).sum()/n/(len(y)-n)-.5*n/(len(y)-n)
def predict(x,y,fold):
    o=np.empty(len(y))
    for f in range(5):
        m=fold!=f
        z=(x-x[m].mean(0))/x[m].std(0).clip(.0001)
        z=np.c_[np.ones(len(y)),z]
        a,b=z[m],y[m]
        def fun(w):
            u=a@w
            return np.logaddexp(0,u).sum()-b@u+w[1:]@w[1:]/2,a.T@(expit(u)-b)+np.r_[0,w[1:]]
        fit=minimize(fun,np.zeros(a.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':500})
        assert fit.success
        o[~m]=expit(z[~m]@fit.x)
    return o
def probe(label,m,Y,X,extra):
    g=doc[m];y=Y[:,m].astype(float)
    folds=np.random.default_rng(42).permutation(len(l))%5
    pred=[predict(z[m],y.mean(0),folds[g]) for z in (X,np.c_[X,extra])]
    vals=[auc(y.ravel(),np.tile(z,len(y))) for z in pred]
    gain=((y-pred[0])**2-(y-pred[1])**2).mean(0)
    ci=w@np.bincount(g,gain,minlength=len(l))/(w@np.bincount(g,minlength=len(l)))
    print(label,'n AUC Brier gain CI',len(g),np.round([*vals,gain.mean(),*np.percentile(ci,[2.5,97.5])],6))
def match(label,m,out,threshold):
    idx=np.where(m)[0]
    pairs=cKDTree(q[idx]).query_pairs(.10,p=1,output_type='ndarray')
    a,b=idx[pairs].T
    k=(doc[a]!=doc[b])&(y[a]==y[b])&(j[a]==j[b])&(pred[a]==pred[b])&(abs(js[a]-js[b])>=threshold)
    a,b=a[k],b[k]
    used=set();rows=[]
    for t in np.argsort(abs(q[a]-q[b]).sum(1)):
        i,r=a[t],b[t]
        if i in used or r in used:continue
        used.update((i,r))
        rows.append((i,r) if js[i]>js[r] else (r,i))
    if not rows:return
    hi,lo=np.array(rows).T
    print(label,threshold,len(rows),'mean TV, JS high/low, score high/low',np.round([abs(q[hi]-q[lo]).sum(1).mean()/2,js[hi].mean(),js[lo].mean(),out[hi].mean()*100,out[lo].mean()*100],4))
    if label=='errors' and threshold==.05:
        for i in [hi[0],lo[0]]:
            print('example',q[i].round(4),round(js[i],4),'teacher votes',p[:3,i].argmax(1),'teacher top probabilities',p[:3,i,pred[i]].round(3))
for ds in ['iemocap','meld','f4']:
 a=np.load(Path('../mm_probe_1218')/(ds+'.npz'))
 p,y,l=[a[k] for k in ['p','y','lengths']]
 p=p.astype(float);p/=p.sum(-1,keepdims=True)
 doc=np.repeat(np.arange(len(l)),l)
 w=np.random.default_rng(42).multinomial(len(l),np.ones(len(l))/len(l),3000)
 q=p[:3].mean(0);js=H(q)-H(p[:3]).mean(0)
 assert js.min()>-1e-12
 pred=q.argmax(1);eye=np.eye(q.shape[1]);j=(q-eye[y]).argmax(1)
 err=p[3:].argmax(2)!=y
 order=np.sort(q)
 X=np.c_[q,order,H(q),eye[pred],q*q,order**2]
 print(ds)
 parts=xlogy(p[:3],p[:3]).mean(0)-xlogy(q,q)
 np.testing.assert_allclose(parts.sum(1),js,atol=1e-12)
 for key,z in [('JS',js),('by_class',parts),('by_rank',np.take_along_axis(parts,q.argsort(1),axis=1))]:
    probe('error_'+key,doc>=0,err,X,z)
 for t in (.02,.05):match('errors',doc>=0,err.mean(0),t)
 if ds=='iemocap':
    exec(Path('experiments/o2_view_quality/score.py').read_text().split('def score(ds)')[0])
    ref=np.load(private/'iemocap.npz')
    np.testing.assert_array_equal(y,ref['y'])
    np.testing.assert_allclose(p[2],ref['tav'],atol=2e-6)
    v=iem(ref['ids'],y)*(1-eye[y])
    keep=v.sum(1)>0
    keep[np.r_[0,l.cumsum()[:-1]]]=False
    assert keep.sum()==1121
    hit=v[np.arange(len(y)),j]>0
    ii=np.arange(len(y))
    for key,z in [('JS',js),('by_class',parts),('rival',np.c_[parts[ii,y],parts[ii,j],js])]:
        probe('hit_'+key,keep,hit[None],np.c_[X,eye[y],eye[j],q[ii,y]],z)
    for t in (.02,.05):match('hits',keep,hit,t)
