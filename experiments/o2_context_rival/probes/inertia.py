import numpy as np
from pathlib import Path
for ds in ['iemocap','meld','f4']:
 a=np.load(Path('../mm_probe_1218')/(ds+'.npz'))
 p,s,y,l=[a[k] for k in ['p','s','y','lengths']]
 doc=np.repeat(np.arange(len(l)),l)
 t=p.argmax(2)
 ok=(t==y).astype(float)
 w=np.random.default_rng(42).multinomial(len(l),np.ones(len(l))/len(l),3000)
 def compare(tag,m,v=ok):
    x=v[:,m].astype(float)
    gap=x[3:]-x[:3]
    den=w@np.bincount(doc[m],minlength=len(l))
    bt=(w@np.bincount(doc[m],gap.mean(0),minlength=len(l)))/np.maximum(1,den)
    print(tag,len(x[0]),np.round(100*np.r_[x[:3].mean(),x[3:].mean(),gap.mean(),np.percentile(bt,[2.5,97.5]),gap.mean(1)],3))
 print(ds)
 compare('all',doc>=0)
 last={};prev=[]
 for i in range(len(y)):
    key=doc[i],s[i]
    prev.append(last.get(key,-1));last[key]=i
 for name,b in [('speaker',np.array(prev)),('adjacent',np.arange(len(y))-1)]:
    valid=(b>=0)&(doc==doc[b])
    sh=valid&(y!=y[b]);st=valid&~sh
    print(name)
    compare('shift',sh);compare('stay',st)
    compare('HER',sh,t==y[b])
    compare('repeat own output on shift',sh,t==t[:,b])
    if name=='adjacent':continue
    compare('first',~valid)
    # Standardize within the subset of labels common to both groups.
    weight=np.minimum(np.bincount(y[sh],minlength=p.shape[-1]),np.bincount(y[st],minlength=p.shape[-1]))
    for m in (sh,st):
        print('standardized',np.round(100*np.average([ok[3:,m&(y==k)].mean()-ok[:3,m&(y==k)].mean() for k in np.where(weight)[0]],weights=weight[weight>0]),3))
    excess=[]
    for pred in t:
        expected=0
        for k in np.unique(y[sh]):
            z=sh&(y==k)
            expected+=np.bincount(pred[z],minlength=p.shape[-1])@np.bincount(y[b[z]],minlength=p.shape[-1])/z.sum()
        excess.append(((pred[sh]==y[b[sh]]).sum()-expected)/sh.sum())
    print('HER excess',np.round(np.array(excess)*100,3))
    for m in (sh,st):
        print('net correct by seed', (ok[3:,m]-ok[:3,m]).sum(1))
