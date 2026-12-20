"""Exact class-pair inversion accounting. No training or tuning."""
from itertools import combinations
import numpy as np

for ds in ['iemocap','meld','f4']:
    a=np.load('../mm_probe_1218/'+ds+'.npz')
    y=a['y']
    p=a['p'].astype(float)
    q=p[:3].mean(0)
    assert p.min()>0
    results=[]
    for s in p[3:]:
        rows=[]
        for i,j in combinations(range(q.shape[1]),2):
            def margins(x):
                r=np.log(x[:,i])-np.log(x[:,j])
                return r[y==i,None]-r[None,y==j]
            t,u=margins(q),margins(s)
            win=(t>0)&(u<0)
            lose=(t<0)&(u>0)
            def both(x):
                keep=np.minimum(x[:,i],x[:,j])>np.delete(x,[i,j],axis=1).max(1)
                return keep[y==i,None]&keep[None,y==j]
            relevant=both(s)
            from_teacher=both(q)
            gain=((t>0)+.5*(t==0)).mean()-((u>0)+.5*(u==0)).mean()
            assert abs(gain-win.mean()+lose.mean())<1e-6
            rows.append([gain,win.mean(),lose.mean(),(win&relevant).mean(),(lose&relevant).mean(),(win&from_teacher).mean(),(lose&from_teacher).mean()])
        results.append(100*np.mean(rows,0))
    print(ds,'teacher minus student AUC, fixes, harms, student top2 fixes/harms, teacher top2 fixes/harms')
    print(np.round(np.vstack([results,np.mean(results,0)]),4))
