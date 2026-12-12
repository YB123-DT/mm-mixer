import os
import json
import torch
from run import read,base,MixerConfig,build_model,CSSDialogueDataset,collate_dialogues

from dialogue_mixer.loss import dialogue_loss
torch.set_num_threads(1)
counts={}
for ds in ['iemocap','meld']:
    cfg=read(base/f'runs/{ds}_O2_seed0/config.json')
    c=MixerConfig(**cfg['model'])
    data=CSSDialogueDataset(cfg['training']['pickle'],ds,'train',dialogue_ids=cfg['train_dialogue_ids'])
    raw=collate_dialogues([data[i] for i in range(8)])
    batch={k:raw[k] for k in ('t','a','v','qmask','umask','labels')}
    batch['v'][:,0]=0
    for mode in ['s4']+read(__import__('pathlib').Path('plan.json')):
        torch.manual_seed(12)
        os.environ['AXIS_MODE']=mode
        m=build_model(c).eval()
        out=m(batch)
        assert out['hidden'][~out['available']].eq(0).all()
        count=sum(p.numel() for p in m.parameters())
        counts[mode+'_'+ds]=count
        assert len(m.blocks)==4 and all(b is m.blocks[0] for b in m.blocks)
        if mode=='s4':
            ref=out['logits'].detach()
            continue
        torch.testing.assert_close(out['logits'],ref,rtol=0,atol=0)
        valid=batch['umask'].bool()
        assert len(out['answers'])==4
        loss=dialogue_loss(out,batch['labels'])['loss']
        logits=out['answers'] if mode in ('R1','R3') else [out['logits']]
        expected=sum(torch.nn.functional.cross_entropy(x[valid],batch['labels'][valid]) for x in logits)/len(logits)
        torch.testing.assert_close(loss,expected)
        params=[m.blocks[0].temporal.qkv.weight]
        if mode in ('R2','R3'):
            params.extend([m.feedback.weight,m.carry.weight])
        before=[p.detach().clone() for p in params]
        loss.backward()
        torch.optim.AdamW(m.parameters(),lr=.001).step()
        for p,initial in zip(params,before):
            assert p.grad.isfinite().all() and p.grad.norm()>0 and not torch.equal(initial,p)
        assert m(batch)['hidden'][~out['available']].eq(0).all()
        alt={k:v.clone() for k,v in batch.items()}
        for k in 'tav':
            alt[k][:,2:]=0
        with torch.no_grad():
            torch.testing.assert_close(m(batch)['logits'][:,:2],m(alt)['logits'][:,:2])
        print(ds,mode,count,'ok')
open('checks.json','w').write(json.dumps(counts,indent=2)+'\n')
