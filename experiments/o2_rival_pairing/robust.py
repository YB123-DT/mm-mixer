"""Give each recipient equal weight across its donors. Check a history-specific difference in differences."""
from pathlib import Path
import numpy as np
root=Path('../mm_probe_1218')
for ds in ['iemocap','meld','f4']:
 a=np.load(root/(ds+'.npz'))
 y,l,p=a['y'],a['lengths'],a['p']
 s=np.load(root/(ds+'_single.npy'))
 doc=np.repeat(np.arange(len(l)),l)
 valid=np.arange(len(y))!=np.repeat(np.r_[0,l.cumsum()[:-1]],l)
 mask=np.eye(p.shape[-1])[y]
 votes=np.eye(p.shape[-1])[(p-mask).argmax(-1)]
 alone=np.eye(p.shape[-1])[(s-mask).argmax(-1)]
 rows=[]
 for k in range(3):
    keep=np.arange(3)!=k
    u=s[:3][keep].mean(0)
    j=(p[:3][keep].mean(0)-mask).argmax(-1)
    prev=(u-mask).argmax(-1)
    i=np.flatnonzero(valid)
    key=y[i]*100+prev[i]
    b,c=np.where((key[:,None]==key)&(doc[i,None]!=doc[i]))
    b,c=i[b],i[c]
    use=np.abs(u[b]-u[c]).sum(1)<=.1
    b,c=b[use],c[use]
    cnt=np.bincount(b,minlength=len(y))
    def effect(v):
        return np.bincount(b,weights=v[b,j[b]]-v[b,j[c]],minlength=len(y))/cnt.clip(1)
    hist=effect(votes[k+3]-votes[k])
    plain=effect(alone[k+3]-alone[k])
    rows.append(np.stack([cnt>0,hist,plain,hist-plain]))
    print(ds,k,np.round(100*np.stack([hist,plain,hist-plain])[:,cnt>0].mean(1),3))
 totals=np.sum(rows,0)
 print('pooled',ds,np.round(100*totals.sum(1)[1:]/totals[0].sum(),3))
