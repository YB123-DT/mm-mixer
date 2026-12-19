"""Cross-fitted predictive information of turn identity beyond class confusion."""
from pathlib import Path
import itertools,torch
torch.set_num_threads(1)
for ds in ['iemocap','meld']:
    pool=Path('..')/('O2_KDCountI_20261213' if ds=='iemocap' else 'O2_KDCount_20261213')
    banks=[torch.load(pool/f's{s}'/(ds+'.pt'),map_location='cpu',weights_only=False) for s in (0,1,42,43,44)]
    y=torch.cat([r[1] for r in banks[0].values()])
    p=torch.stack([torch.cat([r[0] for r in b.values()]) for b in banks]).double()
    r=p*(1-torch.nn.functional.one_hot(y,p.size(-1)))
    def norm(a):return a/a.sum(-1,keepdim=True)
    def log(a):return a.clamp_min(1e-30).log()
    for n in range(1,5):
        stats=[]
        for idx in itertools.combinations(range(5),n):
            a=r[list(idx)].mean(0)
            b=r[[k for k in range(5) if k not in idx]].mean(0)
            c=torch.zeros_like(p[0,:p.size(-1)]).index_add_(0,y,a)
            null=norm(c)[y]
            ratio=log(norm(a))-log(null)
            gain=(b*ratio).sum()/b.sum()
            fitted=(a*ratio).sum()/a.sum()
            # Pythagorean identity for any class-only competitor predictor (here uniform).
            uniform=(1-torch.nn.functional.one_hot(y,p.size(-1)))/(p.size(-1)-1)
            check=(a*(log(null)-log(uniform))).sum()
            torch.testing.assert_close(check,(a.sum(1,keepdim=True)*null*(log(null)-log(uniform))).sum())
            stats.append([fitted,gain])
        vals=torch.stack([torch.stack(x) for x in stats])
        print(ds,n,'in-pool and disjoint gains in nats per residual mass',vals.mean(0).tolist(),'disjoint range',float(vals[:,1].min()),float(vals[:,1].max()))
