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
        assert not torch.equal(ref,out["logits"])
        p=m.blocks[0].modality.value.weight if mode=="no_l" else t.qkv.weight
        origin=p.detach().clone()
        assert count==cfg["parameter_count"]
        out['logits'].square().mean().backward()
        for block in m.blocks:
            assert (block.temporal.qkv.weight.grad is None) == (mode=="no_l")
            assert (block.ffn[0].weight.grad is None) == (mode=="no_d")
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
