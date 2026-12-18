"""Run with the same inputs as inertia.py."""
from itertools import permutations
from pathlib import Path
import numpy as np
for ds in ['iemocap','meld','f4']:
 a=np.load(Path('../mm_probe_1218')/(ds+'.npz'))
 p,s,y,l=[a[k] for k in ['p','s','y','lengths']]
 doc=np.repeat(np.arange(len(l)),l)
 last={};b=[]
 for i in range(len(y)):
    key=doc[i],s[i]
    b.append(last.get(key,-1));last[key]=i
 b=np.array(b)
 sh=(b>=0)&(y!=y[b]);st=(b>=0)&~sh
 t=p.argmax(2)
 ens=p[:3].mean(0).argmax(1)
 n,c=p.shape[1:]
 def wf(z):
    cm=np.bincount(y*c+z,minlength=c*c).reshape(c,c)
    return 100*(cm.sum(1)*2*cm.diagonal()/(cm.sum(1)+cm.sum(0)).clip(1)).sum()/n
 def metrics(z):
    return np.array([wf(z),100*(z[sh]==y[sh]).mean(),100*(z[st]==y[st]).mean(),100*(z[sh]==y[b[sh]]).mean(),100*(z[sh]==z[b[sh]]).mean()])
 print(ds,'WF1 shift stay HER repeat')
 for name,arr in [('CE',t[:3]),('ensemble',[ens]),('KD',t[3:])]:
    print(name,np.mean([metrics(z) for z in arr],0).round(3))
 for name,group in [('shift',sh),('stay',st)]:
    # Hold previous prediction fixed at the same teacher ensemble for all six models
    m=group&(ens[b]==y[b])
    print(name,'previous ensemble correct',m.sum(),'CE/ens/KD repeats',np.round([100*(z[...,m]==ens[b[m]]).mean() for z in [t[:3],ens,t[3:]]],3))
 def parts(x,z):
    groups=[sh,st,b<0]
    contrib=np.zeros(3)
    for order in permutations(range(3)):
        cur=x.copy()
        for k in order:
            old=wf(cur)
            cur[groups[k]]=z[groups[k]]
            contrib[k]+=(wf(cur)-old)/6
    assert np.isclose(contrib.sum(),wf(z)-wf(x))
    return contrib
 for name,src,dst in [('CE->KD',t[:3],t[3:]),('CE->ensemble',t[:3],[ens]*3),('ensemble->KD',[ens]*3,t[3:])]:
    out=np.stack([parts(x,z) for x,z in zip(src,dst)])
    print(name,'shift stay first',out.mean(0).round(4),'seed shift',out[:,0].round(4))
