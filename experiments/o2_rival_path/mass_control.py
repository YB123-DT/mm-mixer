"""Additional true-mass control. Two seed-0 runs, not one teacher trajectory."""
from zkd import BASE,ROOT,TV,read,write,digest,torch
for ds in ['iemocap','meld','f4']:
    def load(path):return torch.load(path,weights_only=False,map_location='cpu')
    def flat(b):
        return torch.cat([v[0] for v in b.values()]).double()
    f4=ds=='f4'
    src=TV/'f4.pt' if f4 else BASE/'O2_CountPure1219'/ds/'1'/(ds+'.pt')
    ref=load(src)
    p=flat(ref)
    if f4:
        b=load(BASE/'O2_Support_20261215/f4.bundle')
        assert list(ref)==b['keys']
        y=b['y']
        torch.testing.assert_close(p,b['p'][:,0].double())
    else:
        assert digest(src)==read(src.with_suffix('.json'))['cache']
        y=torch.cat([v[1] for v in ref.values()])
    gold=torch.nn.functional.one_hot(y,p.shape[1]).bool()
    torch.testing.assert_close(p.sum(1),torch.ones(len(p)).double(),atol=1e-6,rtol=1e-6)
    print(ds,'reference residual mass',1-p[gold].mean().item())
    source=BASE/('O2_KDStage_20261214' if ds=='iemocap' else 'O2_KDStageCross_20261214')
    pre='' if ds=='iemocap' else ds+'_'
    zs=[]
    for e in ([10,20,40,60,100] if not pre else [5,10,20,30,50]):
        raw=load(source/f'{pre}logits{e}.pt')
        bank=load(source/f'{pre or "kd"}{e}.pt')
        assert list(raw)==list(ref)
        assert torch.equal(y,torch.cat([bank[k][1] for k in ref]))
        zs.append(torch.cat([(raw[k] if pre else raw[k][0])[0] for k in ref]).double())
    r=torch.stack(zs).masked_fill(gold,-torch.inf).softmax(-1)
    vote=torch.nn.functional.one_hot(r.argmax(-1),p.shape[1]).double().mean(0)
    for tag,v in [('A0',p),('A2',r.mean(0)),('A3',vote)]:
        q=p if tag=='A0' else torch.where(gold,p,v*(1-p[gold][:,None]))
        q=q.float()
        torch.testing.assert_close(q.sum(1),torch.ones(len(p)))
        assert q.min()>=0
        if f4:bank={k:t[None] for k,t in zip(ref,q.split([v.shape[1] for v in ref.values()]))}
        else:bank={k:(t,ref[k][1]) for k,t in zip(ref,q.split([len(v[1]) for v in ref.values()]))}
        path=ROOT/f'{ds}_{tag}.pt'
        torch.save(bank,path)
        write(path.with_suffix('.json'),dict(cache=digest(path),reference=digest(src),stages=read(ROOT/f'{ds}_P0.json')['source'],alpha=1.,temperature=1.,variant=tag))
        print(tag,'TV from anchor',.5*(p-q).abs().sum(1).mean().item())
    print('final residual mass',1-flat(load(ROOT/f'{ds}_P0.pt'))[gold].mean().item())
