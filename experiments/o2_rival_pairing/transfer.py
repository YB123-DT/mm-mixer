"""Compare KD with a teacher omitted from each reference pair."""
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
 W=np.random.default_rng(42).multinomial(len(l),np.ones(len(l))/len(l),3000)
 for rad in [1,.1,.05]:
    totals=[]
    for k in range(3):
        keep=np.arange(3)!=k
        u=s[:3][keep].mean(0)
        j=(p[:3][keep].mean(0)-mask).argmax(-1)
        prev=(u-mask).argmax(-1)
        i=np.flatnonzero(valid)
        key=y[i]*100+prev[i]
        b,c=np.where((key[:,None]==key)&(doc[i,None]!=doc[i]))
        b,c=i[b],i[c]
        use=np.abs(u[b]-u[c]).sum(1)<=2*rad
        b,c=b[use],c[use]
        def tally(z):
            return np.bincount(doc[b]*len(l)+doc[c],weights=z,minlength=len(l)**2).reshape(len(l),len(l))
        def effect(v):return tally(v[b,j[b]]-v[b,j[c]])
        alone=np.eye(p.shape[-1])[(s-mask).argmax(-1)]
        totals.append([tally(np.ones(len(b))),effect(votes[k]),effect(votes[k+3]),effect(alone[k+3]-alone[k])])
    n,ce,kd,plain=np.sum(totals,0)
    def boot(x):return ((W@x)*W).sum(1)
    print(ds,rad,np.round(100*np.r_[ce.sum()/n.sum(),kd.sum()/n.sum(),(kd-ce).sum()/n.sum(),np.percentile(boot(kd-ce)/boot(n),[2.5,97.5])],2))
    interaction=kd-ce-plain
    print('current only, interaction and CI',np.round(100*np.r_[plain.sum()/n.sum(),interaction.sum()/n.sum(),np.percentile(boot(interaction)/boot(n),[2.5,97.5])],2))
