from correction import data, seeds, np
for j,ds in enumerate(['iemocap','meld']):
 for k,(p,y,mu,doc,_) in enumerate(data[j]):
    a=(mu-p)[y]
    norm=lambda x:x/x.sum(1,keepdims=True).clip(1e-30)
    r=norm(p*~y)
    t=norm(mu*~y)
    err=lambda x:np.square(x-mu).sum()/np.square(p-mu).sum()
    mass=mu*y+(1-mu[y,None])*r
    rivals=p*y+(1-p[y,None])*t
    print(ds,seeds[k],np.round([p[y].mean(),a.mean(),abs(a).mean(),np.mean(abs(a)>=.01),1-err(mass),1-err(rivals)],4))
    def kl(v,w):
        return (v*np.log(v.clip(1e-30)/w.clip(1e-30))).sum()
    masskl=kl(mu[y],p[y])+kl((mu*~y).sum(1),(p*~y).sum(1))
    restkl=kl((mu*~y).sum(1)[:,None]*t,(mu*~y).sum(1)[:,None]*r)
    assert np.isclose(masskl+restkl,kl(mu,p))
    print('KL',ds,seeds[k],masskl/kl(mu,p),restkl/kl(mu,p))
