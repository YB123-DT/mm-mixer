"""Condition on the unordered competitor set and distill its assignment."""
import os,sys,json
from pathlib import Path
import torch
from torch.nn import functional as F
root=Path.cwd()
arc=root.parent/'O2_KDHigh_20261213/iemocap'
sys.path[:0]=[str(arc/'code'),str(arc)]
import kd
torch.set_num_threads(1)
kd.ALPHA=1.
seed=int(sys.argv[1])
job=root/str(seed)
job.mkdir()
os.chdir(job)
for name in ['base','code','source_commit.txt','iemocap.pt','iemocap.json']:
    Path(name).symlink_to(arc/'T1_A1'/name)
full,single,y,first=torch.load(root.parent/'O2_ContextRival_1217/diag.pt',weights_only=True)['train']
bank=torch.load('iemocap.pt',weights_only=False)
q=torch.cat([r[0] for r in bank.values()])
torch.testing.assert_close(full.mean(0),q,atol=2e-6,rtol=1e-5)
assert torch.equal(y,torch.cat([r[1] for r in bank.values()]))
u=single.mean(0)
ids=dict(zip(bank,torch.arange(len(y)).split([len(r[1]) for r in bank.values()])))
j=(q-F.one_hot(y,6)).argmax(1)
a=(u-F.one_hot(y,6)).argmax(1)
doc=first.long().cumsum(0)
assert len(bank)==int(doc[-1])
edges=[]
for key in (6*y+a).unique():
    ix=torch.where((6*y+a==key)&~first)[0]
    b,c=torch.triu_indices(len(ix),len(ix),offset=1)
    b,c=ix[b],ix[c]
    ok=(doc[b]!=doc[c])&(j[b]!=j[c])&((u[b]-u[c]).abs().sum(1)<=.1)
    edges.append(torch.stack([b[ok],c[ok]]))
b,c=torch.cat(edges,1)
assert len(b)>0 and (y[b]==y[c]).all()
print('edges',len(b),'turns',len(torch.cat([b,c]).unique()),flush=True)
def odds(z,l,r,x,w):
    return (z[l,x]-z[l,w])-(z[r,x]-z[r,w])
t=odds(q.clamp_min(1e-30).log(),b,c,j[b],j[c]).sigmoid()
assert (t>=.49999).all()
def attach(net,inputs,out):
    if not net.training:return
    batch=inputs[0]
    ix=torch.cat([ids[k] for k in batch['dialogue_ids']])
    rev=torch.full_like(y,-1)
    rev[ix]=torch.arange(len(ix))
    take=(rev[b]>=0)&(rev[c]>=0)
    l,r=b[take],c[take]
    out['pairs']=[z.to(out['logits'].device) for z in (rev[l],rev[r],j[l],j[r],t[take])]
build=kd.train.build_model
def make(config):
    model=build(config)
    model.register_forward_hook(attach)
    return model
orig=kd.distill
def loss(output,labels,auxiliary_weight,class_weights=None):
    base=orig(output,labels,auxiliary_weight,class_weights)['loss']
    l,r,x,w,target=output['pairs']
    z=output['logits'][output['target'][0]]
    h=odds(z,l,r,x,w)
    reg=F.binary_cross_entropy_with_logits(h,target,reduction='sum')/max(1,len(l))
    return {'loss':base+.05*reg}
kd.train.build_model=make
kd.run('check','iemocap',seed)
cfg=kd.setup('iemocap',seed)
net=make(kd.train.MixerConfig(**cfg['model']))
batch=next(iter(kd.loader(cfg,'train')))
out=net(batch)
valid=batch['umask']
out['target']=(valid,torch.cat([bank[key][0] for key in batch['dialogue_ids']]))
val=loss(out,batch['labels'],0)['loss']
grad=torch.autograd.grad(val,out['logits'])[0]
assert torch.isfinite(grad).all() and not grad[~batch['umask']].any()
l,r,x,w,target=out['pairs']
assert len(l)
z=out['logits'][batch['umask']]
torch.testing.assert_close(odds(z,l,r,x,w),odds(z+torch.arange(6),l,r,x,w),atol=2e-6,rtol=1e-5)
assert not torch.allclose(grad[batch['umask']],(z.softmax(-1)-out['target'][1])/len(z))
Path('pair.json').write_text(json.dumps(dict(seed=seed,weight=.05,radius=.05,source=kd.digest(root/'train_pair.py'),target=kd.digest('iemocap.pt'),edges=len(b))))
print('verified gradient and invariance',flush=True)
kd.distill=loss
kd.run('train','iemocap',seed)
kd.run('verify','iemocap',seed)
Path('verified').touch()
