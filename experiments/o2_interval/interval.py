"""One frozen teacher, two causal context conditions, fixed pair mass."""
from pathlib import Path
import os,sys,json,torch
import torch.nn.functional as F
root=Path.cwd()
ds,mode=sys.argv[1:3]
arc=root.parent/'O2_KDHigh_20261213'/ds
sys.path[:0]=[str(arc/'code'),str(arc)]
import kd
torch.set_num_threads(1)
kd.ALPHA=1.
src=root.parent/'O2_CountPure1219'/ds/'1'
path=src/(ds+'.pt')
meta=kd.read(path.with_suffix('.json'))
assert kd.digest(path)==meta['cache']
ref=torch.load(path,map_location='cpu',weights_only=False)
if mode=='prepare':
    os.chdir(arc)
    cfg=kd.setup(ds,0)
    ckpt=arc/'base'/f'{ds}_O2_seed0'/'best_test.pt'
    assert kd.digest(ckpt)==meta['teachers']['0']
    net=kd.reload_model(cfg,ckpt)
    cur=[]
    with torch.no_grad():
        for b in kd.loader(cfg,'train'):
            m=b['umask']
            p,y=zip(*(ref[i] for i in b['dialogue_ids']))
            torch.testing.assert_close(net(b)['logits'][m].softmax(-1),torch.cat(p),atol=2e-5,rtol=1e-4)
            single={key:b[key][m].unsqueeze(1) for key in ['t','a','v','qmask','umask']}
            cur.extend(net(single)['logits'][:,0].softmax(-1).split([len(v) for v in y]))
    assert list(ref)==cfg['train_dialogue_ids'] and len(cur)==len(ref)
    for x,(p,_) in zip(cur,ref.values()):
        torch.testing.assert_close(x[0],p[0],atol=2e-5,rtol=1e-4)
    torch.save(dict(zip(ref,cur)),root/(ds+'.pt'))
    sys.exit()
cur=torch.load(root/(ds+'.pt'),weights_only=True)
assert list(cur)==list(ref)
seed=int(sys.argv[3])
job=root/ds/mode/str(seed)
job.mkdir(parents=True)
os.chdir(job)
for k in ['base','code','source_commit.txt']:Path(k).symlink_to(arc/k)
Path(ds+'.pt').symlink_to(path)
meta.update(method=mode,context_hash=kd.digest(root/(ds+'.pt')))
Path(ds+'.json').write_text(json.dumps(meta))
orig=kd.train.build_model
def attach(model,inputs,out):
    if model.training:
        out['cur']=torch.cat([cur[i] for i in inputs[0]['dialogue_ids']]).to(out['logits'].device)
def build(cfg):
    model=orig(cfg)
    model.register_forward_hook(attach)
    return model
kd.train.build_model=build

@torch.no_grad()
def target(p,y,x,z,kind):
    i=torch.arange(len(y),device=y.device)
    r=p.scatter(1,y[:,None],-1).argmax(1)
    mass=p[i,y]+p[i,r]
    a=p[i,y]
    b=mass*x[i,y]/(x[i,y]+x[i,r]).clamp_min(1e-30)
    u=mass*(z[i,y]-z[i,r]).sigmoid()
    v=u.clamp(torch.minimum(a,b),torch.maximum(a,b)) if kind=='interval' else (a+b)/2
    t=p.clone()
    t[i,y]=v.clamp_min(0).minimum(mass)
    t[i,r]=mass-t[i,y]
    return t

def loss(out,labels,*args,**kwargs):
    mask,p=out['target']
    z=out['logits'][mask]
    t=target(p,labels[mask],out['cur'],z,mode)
    return {'loss':F.kl_div(z.log_softmax(-1),t,reduction='batchmean')}
assert mode in ['interval','middle']
kd.run('check',ds,seed)
cfg=kd.setup(ds,seed)
b=next(iter(kd.loader(cfg,'train')))
net=build(kd.train.MixerConfig(**cfg['model']))
out=net(b)
m=b['umask']
p=torch.cat([ref[i][0] for i in b['dialogue_ids']])
out['target']=(m,p)
z=out['logits']
t=target(p,b['labels'][m],out['cur'],z[m],mode)
torch.testing.assert_close(t.sum(1),torch.ones(len(t)))
torch.testing.assert_close(target(p,b['labels'][m],p,z[m],mode),p)
assert t.min()>=0
v=loss(out,b['labels'])['loss']
g=torch.autograd.grad(v,z,retain_graph=True)[0]
torch.testing.assert_close(g[m],(z[m].softmax(1)-t)/len(p))
assert not g[~m].any()
v.backward()
assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in net.parameters())
del net,out,z,v
kd.distill=loss
kd.run('train',ds,seed)
kd.run('verify',ds,seed)
Path('verified').touch()
