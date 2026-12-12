import os,torch,json,itertools
from pathlib import Path
from run import base,read,build_model,MixerConfig,CSSDialogueDataset,collate_dialogues
torch.set_num_threads(1)
cfg=read(base/'runs/iemocap_O2_seed0/config.json')
data=CSSDialogueDataset(cfg['training']['pickle'],'iemocap','train',dialogue_ids=cfg['train_dialogue_ids'])
batch=collate_dialogues([data[i] for i in range(4)])
counts={}
for mode in ['baseline','separate','joint']:
    os.environ['AXIS_MODE']=mode
    torch.manual_seed(12)
    model=build_model(MixerConfig(**cfg['model'])).eval()
    out=model(batch)['logits']
    if mode=='baseline':
        ref=out.detach()
        continue
    assert torch.equal(out,ref)
    count=sum(p.numel() for p in model.parameters())
    assert count==cfg['parameter_count']+2*(27 if mode=='separate' else 135)
    counts[mode+'_iemocap']=count
    out.square().mean().backward()
    params=[p for k,p in model.named_parameters() if k.endswith(('.routes','.cross'))]
    assert all(p.grad.isfinite().all() and p.grad.norm()>0 for p in params)
    before=[p.detach().clone() for p in params]
    torch.optim.AdamW(model.parameters()).step()
    assert all(not torch.equal(x,p) for x,p in zip(before,params))
    for b in model.blocks:
        m=b.modality
        a=torch.tensor(list(itertools.product([False,True],repeat=3)))[None]
        v=torch.randn(1,8,3,256)
        y,w=m(v,a,None)
        u=m.value(m.norm(v)*a[...,None]).reshape(1,8,12,64)
        torch.testing.assert_close(y,(v+(w@u).reshape_as(v))*a[...,None],atol=2e-6,rtol=1e-5)
        assert not y[~a].any()
        assert torch.equal(w[0,-1].reshape(3,4,3,4).diagonal(dim1=1,dim2=3).permute(2,0,1),m.routes)
        if mode=='separate':
            assert not w[...,~m.same_view].any()
    alt={k:v.clone() for k,v in batch.items() if torch.is_tensor(v)}
    for k in 'tav':
        alt[k][:,2:]=0
    torch.testing.assert_close(model(batch)['logits'][:,:2],model(alt)['logits'][:,:2])
print(counts)
Path('checks.json').write_text(json.dumps(counts)+'\n')
