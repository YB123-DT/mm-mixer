"""Does confidence agreement miss instability in the leading competitor?"""
import itertools,json,torch
from pathlib import Path
torch.set_num_threads(1)
for ds in ['iemocap','meld']:
    pool=Path('..')/('O2_KDCountI_20261213' if ds=='iemocap' else 'O2_KDCount_20261213')
    bank=[torch.load(pool/f's{s}'/(ds+'.pt'),map_location='cpu',weights_only=False) for s in (0,1,42,43,44)]
    y=torch.cat([r[1] for r in bank[0].values()])
    p=torch.stack([torch.cat([r[0] for r in b.values()]) for b in bank])
    mask=torch.nn.functional.one_hot(y,p.size(-1))
    def alt(x):return (x-mask).argmax(-1)
    stats=[]
    for a,b in itertools.combinations(range(5),2):
        other=[k for k in range(5) if k not in (a,b)]
        q=p[[a,b]].mean(0)
        u=p[other].mean(0)
        main=p[a].argmax(1)==p[b].argmax(1)
        same=alt(p[a])==alt(p[b])
        changed=alt(q)!=alt(u)
        primary=q.argmax(1)!=u.argmax(1)
        # Compare disjoint teacher pools. Equalize observed class and max-probability bins within main agreement.
        key=y*100+torch.clamp((q.max(1).values*20).long(),max=19)
        groups=[]
        for m in (main&same,main&~same):
            n=torch.bincount(key[m],minlength=800)
            hits=torch.bincount(key[m],weights=changed[m].float(),minlength=800)
            groups.append((n,hits/n.clamp_min(1)))
        weights=torch.minimum(groups[0][0],groups[1][0])
        rates=[(w*weights).sum()/weights.sum() for n,w in groups]
        mass=(1-q.gather(1,y[:,None]).flatten()).clamp_min(0)
        tv=.5*(q-u).abs().sum(1)
        if not stats: extra=[]
        extra.append([t[m].mean() for t in [mass,tv] for m in [main&same,main&~same]]+[mass[main&~same].sum()/mass.sum()])
        stats.append([main.float().mean(),(main&~same).float().mean(),changed[main&same].float().mean(),changed[main&~same].float().mean(),*rates,primary[main&same].float().mean(),primary[main&~same].float().mean()])
    r=torch.tensor(stats)*100
    print(ds,'main agreement, hidden split, disjoint rival change raw/matched, primary change')
    print([round(float(x),3) for x in r.mean(0)])
    print('matched difference range across 10 splits',round(float((r[:,5]-r[:,4]).min()),3),round(float((r[:,5]-r[:,4]).max()),3))
    print("residual mass and TV by group, fraction of total mass",torch.tensor(extra).mean(0).tolist())
