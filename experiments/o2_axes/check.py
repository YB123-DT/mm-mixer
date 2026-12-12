import os
import json
import torch
from run import read,base,MixerConfig,build_model,CSSDialogueDataset,collate_dialogues

torch.set_num_threads(1)
counts={}
for ds in ['iemocap','meld']:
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
        assert out['hidden'][~out['available']].eq(0).all()
        count=sum(p.numel() for p in m.parameters())
        counts[mode+'_'+ds]=count
        if mode=='baseline':
            ref=out['logits'].detach()
            base_model=m
            continue
        t=m.blocks[0].temporal
        if mode=='joint':
            assert count==cfg['parameter_count']+288
            torch.testing.assert_close(ref,out['logits'])
            p=t.joint
        elif mode=='rank':
            assert count==cfg['parameter_count']-393216
            p=m.blocks[0].ffn[0][0].weight
        elif mode=='share':
            assert m.blocks[0] is m.blocks[1]
            p=t.qkv.weight
        else:
            assert count==cfg['parameter_count']
            loc,code=mode.split('_')
            handles=[]
            for layer in loc:
                block=base_model.blocks[int(layer)-1]
                def capture(b,args):
                    v,a=args[:2]
                    z=(b.temporal.norm(v)*a.unsqueeze(-1)).transpose(1,2).reshape(-1,v.size(1),256)
                    b.temporal.qkv.pre=torch.nn.functional.linear(z,b.temporal.qkv.weight)
                def swap(q,args,z):
                    return torch.cat([u if tag=='H' else v for tag,u,v in zip(code,q.pre.chunk(3,-1),z.chunk(3,-1))],-1)
                handles.extend([block.register_forward_pre_hook(capture),block.temporal.qkv.register_forward_hook(swap)])
            torch.testing.assert_close(out['logits'],base_model(batch)['logits'],atol=2e-5,rtol=1e-4)
            for h in handles:
                h.remove()
            p=m.blocks[int(loc[0])-1].temporal.qkv.weight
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
open('checks.json','w').write(json.dumps(counts,indent=2)+'\n')
