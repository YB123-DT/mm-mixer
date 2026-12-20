"""Train-only screen of dialogue-block residual perturbations."""
import sys,torch
from pathlib import Path
import torch.nn.functional as F
ds=sys.argv[1]
src=Path('../O2_KDHigh_20261213')/ds
pool=Path('../O2_KDCountI_20261213' if ds=='iemocap' else '../O2_KDCount_20261213')
sys.path[:0]=[str(src/'code'),str(src)]
import kd
torch.set_num_threads(2)
seeds=[0,1,42,43,44]
def load(s):
    path=pool/f's{s}'/(ds+'.pt')
    assert kd.digest(path)==kd.read(path.with_suffix('.json'))['cache']
    return torch.load(path,map_location='cpu',weights_only=False)
cache=[load(s) for s in seeds]
P=torch.stack([torch.cat([v[0] for v in data.values()]) for data in cache]).double()
y=torch.cat([v[1] for v in cache[0].values()])
doc=torch.repeat_interleave(torch.arange(len(cache[0])),torch.tensor([len(v[1]) for v in cache[0].values()]))
mask=F.one_hot(y,P.shape[-1]).bool()
def kl(r,q):
    return (r*(r.clamp_min(1e-30).log()-q.clamp_min(1e-30).log())).sum()/len(r)
def cond(q):
    return F.normalize(q.masked_fill(mask,0),p=1,dim=1)
@torch.no_grad()
def probe(k,s):
    path=pool/f'base/{ds}_O2_seed{s}'
    cfg=kd.read(path/'config.json')
    assert cfg['train_dialogue_ids']==list(cache[k])
    net=kd.reload_model(cfg,path/'best_test.pt')
    features=[]
    def hook(module,args):
        features.append(args[0].detach())
    net.classifier.register_forward_pre_hook(hook)
    h=[]
    for b in kd.loader(cfg,'train'):
        net(b)
        h.append(features.pop()[b['umask']])
    h=torch.cat(h)
    z=F.linear(h,net.classifier.weight,net.classifier.bias).double()
    torch.testing.assert_close(z.softmax(1),P[k],atol=1e-5,rtol=1e-4)
    h=F.normalize(h.double())
    r=(P.sum(0)-P[k])/4
    p=P[k]
    def score(q):
        return [float(kl(r,q)),float(kl(r.masked_fill(mask,0),cond(q))-kl(r.masked_fill(mask,0),cond(r)))]
    print(ds,s,'base',score(p),flush=True)
    # Ridge smoother for class residuals, antithetic block signs.
    err=mask.double()-p
    H=h.T@h
    A=torch.linalg.solve(H+torch.eye(len(H))*H.trace()/len(H),h.T)
    for name,idx in [('dialogue',doc),('iid',torch.arange(len(y)))]:
        signs=torch.randint(2,(int(idx.max())+1,12),generator=torch.Generator().manual_seed(2025))[idx]*2-1
        u=(h@(A@(err[:,:,None]*signs[:,None,:]).flatten(1))).view(len(y),-1,12)
        u=u/u.square().mean().sqrt()
        for scale in [.25,.5,1.]:
            q=(z[:,:,None]+scale*torch.cat([u,-u],2)).softmax(1).mean(2)
            # entropy-matched global temperature control
            lo,hi=.5,4.
            ent=lambda v:-torch.special.xlogy(v,v).sum()
            target=ent(q)
            for _ in range(18):
                t=(lo+hi)/2
                if ent((z/t).softmax(1))<target:lo=t
                else:hi=t
            print(ds,s,name,scale,*score(q),*score((z/t).softmax(1)),flush=True)
for k,s in enumerate(seeds):probe(k,s)
