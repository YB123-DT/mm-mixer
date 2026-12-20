"""Does the allowed interval admit a correction toward the other four teachers?"""
import numpy as np
from pathlib import Path
import torch
for ds in ('iemocap','meld'):
    d=np.load(Path('../O2_SingleMatrix1220')/(ds+'0.local.npz'))
    p,mu=d['p'],d['mu']
    ref=torch.load(Path('../O2_CountPure1219')/ds/'1'/(ds+'.pt'),map_location='cpu',weights_only=False)
    np.testing.assert_allclose(p,torch.cat([v[0] for v in ref.values()]).numpy())
    cur=torch.load(ds+'.pt',weights_only=True)
    assert list(cur)==list(ref)
    x=torch.cat(list(cur.values())).numpy()
    y=torch.cat([v[1] for v in ref.values()]).numpy()
    i=np.arange(len(p))
    r=np.where(np.eye(p.shape[1])[y],-1,p).argmax(1)
    a=p[i,y]
    mass=a+p[i,r]
    def endpoint(q):
        return mass*q[i,y]/(q[i,y]+q[i,r]).clip(1e-30)
    b=endpoint(x)
    t=endpoint(mu)
    wide=abs(b-a)>.05
    for name,sel in [('wide',wide),('lower',a-b>.05),('higher',b-a>.05)]:
        print(ds,name,sel.sum(),'same direction, teacher target inside, midpoint closer',
              np.round([((b-a)*(t-a)>0)[sel].mean(),((t-a)*(t-b)<=0)[sel].mean(),
                        (abs((a+b)/2-t)<abs(a-t))[sel].mean()],4))
