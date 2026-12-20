from screen import get,np,softmax
from scipy.spatial.distance import cdist
for ds in ['iemocap','meld','f4']:
    z,y,g,b=get(ds)
    p=softmax(z,-1)
    gold=np.eye(z.shape[-1])[y]
    r=softmax(np.where(gold,-np.inf,z),-1)
    top=r.argmax(-1)
    for k,s in enumerate([0,1,42]):
        a=top[k,-1]
        hits=(top[k,:-1]==a).sum(0)
        t=(np.delete(top[:,-1],k,axis=0)==a).all(0)
        for name in (['both','human'] if b else ['both']):
            if name=='human':
                h=b['h'].numpy()
                valid=b['valid'].numpy().astype(bool)&((h*(1-gold)).sum(1)>0)
                t=h[np.arange(len(y)),a]>0
            else:valid=np.ones(len(y),bool)
            pairs=[]
            key=y*10+a
            for u in np.unique(key):
                l=np.where(valid&(key==u)&(hits>=3))[0]
                j=np.where(valid&(key==u)&(hits<=1))[0]
                if not len(l)*len(j):continue
                d=cdist(p[k,-1,l],p[k,-1,j],'cityblock')/2
                e=cdist(r[k,-1,l],r[k,-1,j],'cityblock')/2
                x,v=np.where((d<=.05)&(e<=.05)&(g[l,None]!=g[j]))
                used=set()
                for ix in np.argsort(d[x,v]+e[x,v]):
                    m,n=l[x[ix]],j[v[ix]]
                    if m not in used and n not in used:
                        pairs.append((m,n));used.update([m,n])
            if pairs:
                l,j=np.array(pairs).T
                print(ds,s,name,len(l),round(t[l].mean(),4),round(t[j].mean(),4),flush=True)
            else:print(ds,s,name,0)
