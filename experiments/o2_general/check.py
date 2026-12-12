import os,torch,json,itertools
from pathlib import Path
from run import base,read,build_model,MixerConfig,CSSDialogueDataset,collate_dialogues
torch.set_num_threads(1)
cfg=read(base/'runs/iemocap_O2_seed0/config.json')
data=CSSDialogueDataset(cfg['training']['pickle'],'iemocap','train',dialogue_ids=cfg['train_dialogue_ids'])
batch=collate_dialogues([data[i] for i in range(4)])
counts={}
for mode in ['baseline','shuffle','drop','tokens']:
    os.environ['AXIS_MODE']=mode
    torch.manual_seed(12)
    model=build_model(MixerConfig(**cfg['model'])).eval()
    out=model(batch)['logits']
    counts[mode]=sum(p.numel() for p in model.parameters())
    if mode=='baseline':
        ref=out.detach()
        state=model.state_dict()
        continue
    assert torch.equal(ref,out)
    counts[mode]=sum(p.numel() for p in model.parameters())
    assert counts[mode]==cfg['parameter_count']+2*(768*512+1024*(mode=='tokens'))
    ps=[p for k,p in model.named_parameters() if k not in state]
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    for step in range(2):
        opt.zero_grad()
        model(batch)['logits'].square().mean().backward()
        before=[p.detach().clone() for p in ps]
        opt.step()
    assert all(p.grad.isfinite().all() and p.grad.norm()>0 and not torch.equal(p,q) for p,q in zip(ps,before))
    alt={k:v.clone() for k,v in batch.items() if torch.is_tensor(v)}
    for k in 'tav':
        alt[k][:,2:]=0
    torch.testing.assert_close(model(batch)['logits'][:,:2],model(alt)['logits'][:,:2])
    for b in model.blocks:
        m=b.modality
        a=torch.tensor(list(itertools.product([False,True],repeat=3)))[None]
        v=torch.randn(1,8,3,256)
        y,w=m(v,a,None)
        assert not y[~a].any() and y.isfinite().all()
        changed=v.clone()
        changed[~a]=100
        torch.testing.assert_close(y,m(changed,a,None)[0])
        if mode=='history':
            m.disable='history'
            torch.testing.assert_close(y[:,:2],m(v,a,None)[0][:,:2])
            assert not torch.equal(y,m(v,a,None)[0])
        m.disable='all'
        assert not torch.equal(y,m(v,a,None)[0])
    if mode=='drop':
        for b in model.blocks: b.modality.disable=''
        model.train()
        snapshot=torch.get_rng_state()
        model(batch)
        assert all(hasattr(b.modality,"drop_rng") for b in model.blocks)
        assert not torch.equal(snapshot,torch.get_rng_state())
print(counts)
Path('checks.json').write_text(json.dumps(counts)+'\n')
