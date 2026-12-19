"""Evaluate the v059 ordered-edge statistic on trained controls."""
import sys
import numpy as np
from pathlib import Path
ds=sys.argv[1]
root=Path('../mm_probe_1218')
data=np.load(root/(ds+'.npz'))
p=data['p']
s=np.load(root/(ds+'_single.npy'))
l,y=data['lengths'],data['y']
doc=np.repeat(np.arange(len(l)),l)
i=np.flatnonzero(np.r_[False,np.diff(doc)==0])
mask=np.eye(p.shape[2])[y]
runs=np.load('../mm_alloc_private/'+ds+'.npz')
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
    def effect(v):
        x=np.eye(p.shape[2])[(v-mask).argmax(1)]
        return (x[b,j[b]]-x[b,j[c]]).sum()
    rows.append([len(b),effect(p[k]),effect(s[k])]+[effect(v) for g in ['0','1','1.5'] for v in runs[g][:,k]])
t=np.sum(rows,0)
ce,*models=(100*t[1:]/t[0]).reshape(-1,2)
print(ds,'pooled ordered pairs',int(t[0]),'scale, KD minus CE full, single, interaction pp')
for name,z in zip(['0','1','1.5'],models):
    v=z-ce
    print(name,np.round(np.r_[v,v[0]-v[1]],3))
    if name=='1':
        target=[2.23,-.10] if ds=='iemocap' else [3.60,-1.12]
        np.testing.assert_allclose(v,target,atol=.01)
