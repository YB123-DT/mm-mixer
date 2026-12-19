from pathlib import Path
import numpy as np
from allocation import terms
import torch
torch.set_num_threads(1)
for ds in ['iemocap','meld','f4']:
    root=Path('../mm_probe_1218')
    data=np.load(root/(ds+'.npz'))
    p=data['p'].astype(float)
    s=np.load(root/(ds+'_single.npy')).astype(float)
    l,y=data['lengths'],data['y']
    doc=np.repeat(np.arange(len(l)),l)
    i=np.flatnonzero(np.r_[False,np.diff(doc)!=1])
    mask=np.eye(p.shape[2])[y]
    rows=[]
    for k in range(3):
        keep=np.arange(3)!=k
        q=p[:3][keep].mean(0)
        u=s[:3][keep].mean(0)
        j=(q-mask).argmax(1)
        key=(y*100+(u-mask).argmax(1))[i]
        left,right=np.where((key[:,None]==key)&(doc[i,None]!=doc[i]))
        b,c=i[left],i[right]
        use=(np.abs(u[b]-u[c]).sum(1)<=.1)
        b,c=b[use],c[use]
        deg=np.bincount(b,minlength=len(y))
        w=1/np.sqrt(deg[b].astype(float)*deg[c])
        def effect(v):
            x=np.eye(p.shape[2])[(v-mask).argmax(1)]
            return np.average(x[b,j[b]]-x[b,j[c]],weights=w)
        assert abs(effect(u))<1e-12
        assert abs(effect(np.eye(p.shape[2])[(y+1)%p.shape[2]]))<1e-12
        delta=[effect(v[k+3])-effect(v[k]) for v in (p,s)]
        q=torch.tensor(q[i]);q=q/q.sum(1,keepdim=True)
        def loss(v):return terms(torch.tensor(v[i]).clamp_min(1e-100).log(),q,torch.tensor(y[i])).numpy()
        gain=[loss(v[k])-loss(v[k+3]) for v in (p,s)]
        rows.append(np.r_[100*np.array(delta),100*(delta[0]-delta[1]),gain[0],gain[1],gain[0]-gain[1]])
    print(ds,'symmetric full/single/interaction pp; CE minus KD KL (binary, marginal, allocation) full/single/interaction nats')
    print(np.round(rows,6));print('mean',np.round(np.mean(rows,0),6))
