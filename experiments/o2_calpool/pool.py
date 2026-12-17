import numpy as np
from scipy.special import softmax,rel_entr
from scipy.optimize import minimize,minimize_scalar
import json
from pathlib import Path
src=np.load('../O2_CalPool_1217/iemocap.npz')
names=['tav','tv','ta','av']
x=np.stack([src[k] for k in names],1).astype(float)
y=src['y']
prior=np.array([.5,1/6,1/6,1/6])
def nll(q,y):return -np.log(q[np.arange(len(y)),y].clip(1e-12)).mean()
def fit(p,y):
    z=np.log(p.clip(1e-12))
    t=np.array([minimize_scalar(lambda t:nll(softmax(a/t,axis=-1),y),bounds=(.25,5.),method='bounded').x for a in z.transpose(1,0,2)])
    def objective(w):return nll(pool(p,t,w),y)+.05*rel_entr(w,prior).sum()
    r=minimize(objective,prior,bounds=[(1e-7,1)]*4,constraints={'type':'eq','fun':lambda w:w.sum()-1},method='SLSQP',options={'ftol':1e-10})
    assert r.success
    return t,r.x
def pool(p,t,w):return softmax((np.log(p.clip(1e-12))*(w/t)[None,:,None]).sum(1),axis=1)
fold=np.repeat(np.random.default_rng(42).permutation(len(src['lengths']))%5,src['lengths'])
pred=np.zeros((len(y),4,x.shape[-1]))
for k in range(5):
    v=fold==k
    t,w=fit(x[~v],y[~v])
    pred[v]=np.stack([np.einsum('nvc,v->nc',x[v],prior),pool(x[v],np.ones(4),prior),pool(x[v],t,prior),pool(x[v],t,w)],1)
metrics={}
for name,p in zip(['arithmetic','geo','cal_geo','shrink_geo'],pred.transpose(1,0,2)):
    metrics[name]=[nll(p,y),((p-np.eye(6)[y])**2).sum(1).mean(),(p.argmax(1)==y).mean()]
t,w=fit(x,y)
record=dict(views=names,temps=t.tolist(),weights=w.tolist(),cv=metrics)
print(record)
Path('calibration.json').write_text(json.dumps(record,indent=2))
