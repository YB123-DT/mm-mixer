import torch,json
from pathlib import Path
from run import read,base,MixerConfig,build_model,CSSDialogueDataset,collate_dialogues
from dialogue_mixer.train import move_batch
from dialogue_mixer.surgery import paired_text,split_grads,intervene,record,project
from dialogue_mixer.loss import dialogue_loss

r=torch.tensor([2.,0.])
h=torch.tensor([-1.,1.])
g=r+h
torch.testing.assert_close(project(g,r,h),torch.tensor([1.,2.])*g.norm()/5**0.5)
for b in (r,r*0,-r):
    assert torch.equal(project(g,r,b),g)
counts={}
for ds in ('iemocap','meld'):
    cfg=read(base/f'runs/{ds}_O2_seed0/config.json')
    data=CSSDialogueDataset(cfg['training']['pickle'],ds,'train',dialogue_ids=cfg['train_dialogue_ids'])
    b=move_batch(collate_dialogues([data[i] for i in range(16)]),'cuda')
    torch.manual_seed(13)
    m=build_model(MixerConfig(**cfg['model'])).cuda().train()
    state=torch.cuda.get_rng_state()
    ref=m(b)
    end=torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(state)
    t=paired_text(m,b)
    out=m(b)
    assert torch.equal(torch.cuda.get_rng_state(),end) and torch.equal(ref['logits'],out['logits'])
    torch.cuda.set_rng_state(state)
    text=dict(b,a=torch.zeros_like(b['a']),v=torch.zeros_like(b['v']))
    assert torch.equal(paired_text(m,text),m(text)['logits'].argmax(-1))
    n,parts=split_grads(m,b,out,t)
    opt=torch.optim.AdamW(m.parameters(),lr=.0005)
    dialogue_loss(out,b['labels'])['loss'].backward()
    old={k:p.grad.clone() for k,p in m.named_parameters() if p.grad is not None}
    intervene(parts,'audit')
    assert all(torch.equal(old[k],p.grad) for k,p in m.named_parameters() if k in old)
    records=intervene(parts,'project')
    for k,p in m.named_parameters():
        if k not in old: continue
        if k.endswith('modality.value.weight'):
            torch.testing.assert_close(old[k].norm(),p.grad.norm())
        else:
            assert torch.equal(old[k],p.grad)
    opt.step()
    assert torch.isfinite(record(n,parts,records)).all()
    for mode in read(Path('plan.json')):
        counts[mode+'_'+ds]=sum(p.numel() for p in m.parameters())
    print(ds,n.tolist(),counts)
Path('checks.json').write_text(json.dumps(counts,indent=2)+'\n')
