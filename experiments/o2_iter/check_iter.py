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
    for mode in ['baseline','s2']+read(__import__('pathlib').Path('plan.json')):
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
        assert all(b is m.blocks[0] for b in m.blocks)
        assert len(m.blocks)==int(mode[1])
        assert count==counts['s2_'+ds]
        if mode=='s2':
            base_model.blocks[1]=base_model.blocks[0]
            torch.testing.assert_close(base_model(batch)['logits'],out['logits'],atol=0,rtol=0)
        if mode=='r2':
            features=[]
            hook=m.blocks[0].register_forward_hook(lambda _,args,ret:features.append((args[0],ret[0])))
            m(batch)
            hook.remove()
            torch.testing.assert_close(features[1][0],0.9*features[0][1]+0.1*features[0][0])
        p=t.qkv.weight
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
