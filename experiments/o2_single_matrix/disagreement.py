"""Predict disagreement among the other four teachers on training dialogues."""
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
    slots=torch.einsum('nmd,cmd->nmc',h.reshape(len(h),3,-1),net.classifier.weight.reshape(len(z[0]),3,-1)).double()
    torch.testing.assert_close(slots.sum(1)+net.classifier.bias,z,atol=1e-5,rtol=1e-4)
    other=P[[i for i in range(5) if i!=k]]
    entropy=lambda p:-torch.special.xlogy(p,p).sum(-1)
    mu=other.mean(0)
    js=entropy(mu)-entropy(other).mean(0)
    p=P[k]
    gap=lambda a:a.topk(2,-1).values.diff(dim=-1).neg().squeeze(-1)
    base=torch.cat([p,mask.double(),torch.stack([entropy(p),gap(p),p.max(1).values,p[mask],z.std(1)],1)],1)
    a=slots.softmax(-1)
    b=(z[:,None,:]-slots).softmax(-1)
    extra=torch.cat([slots.flatten(1),entropy(a),gap(a),entropy(b),gap(b),(b-p[:,None]).abs().sum(-1),slots.std(-1)],1)
    np.savez(ds+str(s)+'.local.npz',base=base.numpy(),extra=extra.numpy(),js=js.numpy(),doc=doc.numpy(),p=p.numpy(),mu=mu.numpy())

import numpy as np
for k,s in enumerate(seeds):probe(k,s)
