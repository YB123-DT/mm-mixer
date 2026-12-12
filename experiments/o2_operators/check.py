import os,json,torch
from itertools import product
from pathlib import Path
from run import read,base,MixerConfig,build_model,CSSDialogueDataset,collate_dialogues
from dialogue_mixer.model import transport

torch.set_num_threads(1)
cfg=read(base/'runs/iemocap_O2_seed0/config.json')
data=CSSDialogueDataset(cfg['training']['pickle'],'iemocap','train',dialogue_ids=cfg['train_dialogue_ids'])
raw=collate_dialogues([data[i] for i in range(8)])
batch={k:raw[k] for k in ('t','a','v','qmask','umask','labels')}
batch['v'][:,0]=0
counts={}
for mode in ['baseline']+read(Path('plan.json')):
    os.environ['AXIS_MODE']=mode
    torch.manual_seed(12)
    model=build_model(MixerConfig(**cfg['model'])).eval()
    count=sum(p.numel() for p in model.parameters())
    counts[mode+'_iemocap']=count
    out=model(batch)
    if mode=='baseline':
        ref=out['logits'].detach()
        state=model.state_dict()
        continue
    assert all(torch.equal(model.state_dict()[k],v) for k,v in state.items())
    torch.testing.assert_close(out['logits'],ref,rtol=0,atol=0)
    assert count==cfg['parameter_count']+2*(768 if mode=='rotation' else 4102)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    for step in range(2):
        opt.zero_grad()
        out=model(batch)
        out['logits'].square().mean().backward()
        ps=[p for k,p in model.named_parameters() if k not in state]
        if step:
            assert all(p.grad.isfinite().all() and p.grad.norm()>0 for p in ps)
            before=[p.detach().clone() for p in ps]
        opt.step()
    assert all(not torch.equal(p,q) for p,q in zip(ps,before))
    with torch.no_grad():
        out=model(batch)
        assert not torch.equal(out['logits'],ref)
        assert out['hidden'][~out['available']].eq(0).all()
        alt={k:v.clone() for k,v in batch.items()}
        for k in 'tav':
            alt[k][:,2:]=0
        torch.testing.assert_close(out['logits'][:,:2],model(alt)['logits'][:,:2])
        m=model.blocks[0].modality
        mask=torch.tensor(list(product([False,True],repeat=3)))[None]
        x=torch.randn(1,8,3,256)*mask[...,None]
        allowed=mask[...,None]&mask[...,None,:]
        w=m.mixer.weight*allowed
        if mode=='rotation':
            m.angle.uniform_(-2,2)
        y=transport(m,x,w,allowed)
        expected=w@m.value(x)
        for idx,e in enumerate(m.edges.tolist()):
            i,j=divmod(e,3)
            if mode=='rotation':
                u=m.value(x)[:,:,j]
                v=torch.view_as_real(torch.view_as_complex(u.unflatten(-1,(-1,2)))*torch.exp(1j*m.angle[idx])).flatten(-2)
                torch.testing.assert_close(u.norm(dim=-1),v.norm(dim=-1))
                expected[:,:,i]+=w[:,:,i,j,None]*(v-u)
            else:
                expected[:,:,i]+=allowed[:,:,i,j,None]*m.edge_coeff[idx]*m.up(m.down(x[:,:,j]))
        torch.testing.assert_close(y,expected)
        assert y[~mask].eq(0).all()
    print(mode,count,'ok')
Path('checks.json').write_text(json.dumps(counts,indent=2)+'\n')
