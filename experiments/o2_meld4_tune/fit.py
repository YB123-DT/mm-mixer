import sys, os, json
import torch
from pathlib import Path
from torch.nn import functional as F
from data import root,src,kd,tr,read,train,dev,weights,loader,split

tag,lr,drop,alpha,temp,seed=sys.argv[1:]
lr,drop,alpha,temp=map(float,(lr,drop,alpha,temp))
seed=int(seed)
torch.zeros(1,device='cuda').cpu()
job=root/tag
job.mkdir()
os.chdir(job)
for link in ('base','code','source_commit.txt'):
    Path(link).symlink_to(src/link)
base=kd.setup('meld',seed)
assert set(train+dev)==set(base['train_dialogue_ids']) and not set(train+dev)&set(base['test_dialogue_ids'])
assert base['pickle_sha256']==split['feature_hash']
base.update(train_dialogue_ids=train,test_dialogue_ids=dev)
base['training'].update(lr=lr,dropout=drop,train_ids=train,test_ids=dev)
base['model']['dropout']=drop
assert base['training']['epochs']==50 and base['training']['batch_size']==32
kd.setup=lambda ds,s:base
kd.loader=lambda cfg,part:loader(cfg,cfg[part+'_dialogue_ids'])
kd.ALPHA=alpha
meta=read(root/'teachers.json')
assert kd.digest(root/'logits.pt')==meta['cache']
raw=torch.load(root/'logits.pt',weights_only=False,map_location='cpu')
w=torch.tensor(weights,dtype=torch.double)[:,None,None]
bank={k:(((z/temp).softmax(-1).double()*w).sum(0).float(),y) for k,(z,y) in raw.items()}
q=torch.cat([p for p,y in bank.values()])
assert q.min()>=0 and q.isfinite().all()
torch.testing.assert_close(q.sum(1),torch.ones(len(q)))
torch.save(bank,'meld.pt')
meta.update(cache=kd.digest('meld.pt'),alpha=alpha,temperature=temp,device=os.environ['CUDA_VISIBLE_DEVICES'],
            role='internal test fields are official Dev',source=kd.digest(__file__))
Path('meld.json').write_text(json.dumps(meta,indent=2))
def loss(out,labels,auxiliary_weight,class_weights=None):
    assert class_weights is None
    mask,target=out['target']
    z=out['logits'][mask]
    ce=F.cross_entropy(z,labels[mask])
    kl=F.kl_div((z/temp).log_softmax(-1),target,reduction='batchmean')*temp**2
    return {'loss':(1-alpha)*ce+alpha*kl}

kd.distill=loss
z=torch.randn(8,7,requires_grad=True)
mask=torch.ones(8,dtype=torch.bool)
y=torch.arange(8)%7
v=loss(dict(logits=z,target=(mask,q[:8])),y,0)['loss']
g=torch.autograd.grad(v,z)[0]
expect=((1-alpha)*(z.softmax(-1)-F.one_hot(y,7))+alpha*temp*((z/temp).softmax(-1)-q[:8]))/8
torch.testing.assert_close(g,expect)
kd.run('train','meld',seed)
kd.run('verify','meld',seed)
dest=job/'runs'/f'meld_O2_seed{seed}'
cfg=read(dest/'config.json')
assert cfg['train_dialogue_ids']==train and cfg['test_dialogue_ids']==dev
assert cfg['model']['dropout']==drop and cfg['training']['lr']==lr
best=read(dest/'best_test_metrics.json')
assert len(read(dest/'best_test_predictions.json')['labels'])==1109
Path('dev.json').write_text(json.dumps(dict(tag=tag,lr=lr,dropout=drop,alpha=alpha,T=temp,seed=seed,epoch=best['epoch'],
                                           wf1=100*best['weighted_f1'],acc=100*best['accuracy'],ck=kd.digest(dest/'best_test.pt'))))
