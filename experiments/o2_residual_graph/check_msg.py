import os
import json
import torch
from run import read,base,MixerConfig,build_model,CSSDialogueDataset,collate_dialogues

torch.set_num_threads(1)
counts={}
for ds in ['iemocap']:
    cfg=read(base/f'runs/{ds}_O2_seed0/config.json')
    c=MixerConfig(**cfg['model'])
    data=CSSDialogueDataset(cfg['training']['pickle'],ds,'train',dialogue_ids=cfg['train_dialogue_ids'])
    raw=collate_dialogues([data[i] for i in range(8)])
    batch={k:raw[k] for k in ('t','a','v','qmask','umask','labels')}
    batch['v'][:,0]=0
    for mode in ['baseline']+read(__import__('pathlib').Path('plan.json')):
        torch.manual_seed(12)
        os.environ['AXIS_MODE']=mode
        m=build_model(c).eval()
        out=m(batch)
        if mode=="first":
            assert [b.modality.variant for b in m.blocks]==["graph","baseline"]
        assert out['hidden'][~out['available']].eq(0).all()
        count=sum(p.numel() for p in m.parameters())
        counts[mode+'_'+ds]=count
        if mode=='baseline':
            ref=out['logits'].detach()
            base_model=m
            continue
        assert count==cfg['parameter_count']
        assert not torch.equal(ref,out['logits'])
        for name,weight in m.state_dict().items():
            assert torch.equal(weight,base_model.state_dict()[name])
        p=m.blocks[0].modality.mixer.weight
        origin=p.detach().clone()
        out['logits'].square().mean().backward()
        assert p.grad.isfinite().all() and p.grad.norm()>0
        torch.optim.AdamW(m.parameters(),lr=.001).step()
        assert not torch.equal(origin,p)
        alt={k:v.clone() for k,v in batch.items()}
        for k in 'tav':
            alt[k][:,2:]=0
        with torch.no_grad():
            torch.testing.assert_close(m(batch)['logits'][:,:2],m(alt)['logits'][:,:2])
        print(ds,mode,count,'ok')
from dialogue_mixer.model import messages
from itertools import product
valid=torch.tensor(list(product([False,True],repeat=3))).unsqueeze(0)
u=(torch.randn(1,8,3,8,dtype=torch.double)*valid.unsqueeze(-1)).requires_grad_()
for variant in ('loo','graph'):
    z=messages(u,valid,variant)
    assert z[~valid].eq(0).all()
    for i in range(8):
        x=u[0,i]
        if not valid[0,i].any():
            continue
        for j in range(3):
            other=torch.nn.functional.normalize(x[torch.arange(3)!=j],dim=-1)
            if variant=='loo':
                fit=torch.linalg.solve(other@other.T+0.1*torch.eye(2,dtype=x.dtype),other@x[j])
                ref=x[j]-fit@other
            elif valid[0,i,j]:
                mu=x[valid[0,i]].mean(0)
                t=.25*(x[valid[0,i]].square().mean()+1e-12).sqrt()
                ref=mu+(x[j]-mu).sign()*((x[j]-mu).abs()-t).relu()
            else:
                continue
            torch.testing.assert_close(z[0,i,j],ref)
    assert torch.autograd.grad(z.square().sum(),u)[0].isfinite().all()
    print(variant,'8 masks OK')
open('checks.json','w').write(json.dumps(counts,indent=2)+'\n')
