"""Fit probability-space linear effects on train. Replay actual V interpolation on test."""
import csv,sys
import numpy as np
import torch
from sklearn.metrics import f1_score
from scipy.optimize import lsq_linear
from records import SEEDS,get_data,load_teacher,batches
from value_hooks import install

def solve(p,y):
    base,c,h,full=p
    interaction=full-c-h+base
    X=torch.stack((c-base+interaction/2,h-base+interaction/2),-1).reshape(-1,2)
    torch.testing.assert_close(X.sum(1),(full-base).flatten())
    r=(torch.nn.functional.one_hot(y,base.shape[-1])-base).flatten()
    G=X.T@X
    b=X.T@r
    u=torch.linalg.solve(G,b)
    s=float((b.sum()/G.sum()).clamp(0,1))
    fit=lsq_linear(X.numpy(),r.numpy(),bounds=(0,1),method='bvls')
    assert fit.success
    a,d=fit.x
    assert np.linalg.norm(X.numpy()@fit.x-r.numpy())<=float((X.sum(1)*s-r).norm())+1e-7
    return [*u.tolist(),s,a,d,float(X[:,0].norm()/X[:,1].norm()),float((G[0,0]+G[0,1])*b[1]-(G[1,1]+G[0,1])*b[0])]
@torch.inference_mode()
def run(ds,seed):
    train,test,_,_=get_data(ds,'legacy')
    net,_=load_teacher(ds,'legacy',seed,train,test)
    hooks=[hook for block in net.blocks for hook in install(block)]
    def mix(t,args,out):
        def v(w):return torch.lerp(t.cache['D'],t.cache['Z'],w)
        t.diff=v(t.a)-v(t.b)
        return torch.cat([out[...,:512],v(t.b)],-1)
    for block in net.blocks:
        t=block.temporal
        t.mode='ZZ'
        hooks.append(t.qkv.register_forward_hook(lambda _,args,out,t=t:mix(t,args,out)))
    def predict(rows,weights):
        ys=[]; preds=[]
        for _,batch in batches(rows,'cpu',ds=ds):
            valid=batch['umask'].bool()
            ys.append(batch['y'][valid])
            v=[]
            for a,b in weights:
                for block in net.blocks:
                    block.temporal.a=float(a)
                    block.temporal.b=float(b)
                v.append(net(batch)[valid].double())
            preds.append(torch.stack(v))
        return torch.cat(preds,1),torch.cat(ys)
    endpoints=[(0,0),(1,0),(0,1),(1,1)]
    z,y=predict(train,endpoints)
    fit=solve(z.softmax(-1),y)
    _,_,s,a,b,_,_=fit
    z,y=predict(test,endpoints+[(s,s),(a,b),(b,a)])
    row=[ds,seed,*fit]
    for logits in z:
        row.extend([100*f1_score(y,logits.argmax(1),average='weighted'),torch.nn.functional.cross_entropy(logits,y).item()])
    writer.writerow(row)
    sys.stdout.flush()
    for h in hooks:h.remove()

torch.set_num_threads(3)
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow('dataset seed freeC freeH shared current past ratio numerator DD nDD ZD nZD DZ nDZ ZZ nZZ tied ntied split nsplit swap nswap'.split())
for ds in ('iemocap','meld'):
    for seed in SEEDS:run(ds,seed)
