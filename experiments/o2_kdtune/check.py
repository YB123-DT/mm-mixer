from run import *
from dialogue_mixer.distill import objective,terms
import torch.nn.functional as F
torch.set_num_threads(1)
os.environ['AXIS_MODE']='baseline'
cfg=read(base/'runs/iemocap_O2_seed0/config.json')
c=MixerConfig(**cfg['model'])
ds=CSSDialogueDataset(cfg['training']['pickle'],'iemocap','train',dialogue_ids=cfg['train_dialogue_ids'][:2])
batch=collate_dialogues([ds[0],ds[1]])
counts={}
for mode in ['kd','early','decay','detach','available']:
    os.environ['KD_MODE']=mode
    torch.manual_seed(42)
    m=build_model(c)
    counts[mode]=sum(p.numel() for p in m.parameters())
    assert counts[mode]==2608258+3*257*6
    out=m(batch)
    y=batch['labels']
    loss,w=objective(m,out,y,1)
    assert (w>=0).all() and abs(w.sum()-1)<1e-5
    if mode=='kd':
        m.eval()
        o=m(batch)
        main,aux,kl=terms(m,o,y)
        teacher=o['logits'][batch['umask']].softmax(-1)
        ref=sum((teacher*(teacher.log()-head(o['hidden'][:,:,i])[batch['umask']].log_softmax(-1))).sum(-1).mean()
                for i,head in enumerate(m.students))
        torch.testing.assert_close(kl,ref)
        assert torch.autograd.grad(kl,m.classifier.weight)[0].norm()>0
        altered={**o,'logits':o['logits'].masked_fill(~batch['umask'][...,None],71),
                 'hidden':o['hidden'].masked_fill(~batch['umask'][...,None,None],99)}
        torch.testing.assert_close(terms(m,altered,y),(main,aux,kl))
    if mode=='detach':
        assert torch.autograd.grad(terms(m,out,y)[2],m.classifier.weight,allow_unused=True)[0] is None
    if mode=='available':
        empty=dict(out,available=torch.zeros_like(out['available']))
        assert terms(m,empty,y)[2].item()==0
    if mode in ('early','decay'):
        assert objective(m,out,y,21)[1][-1]==0
    before=m.students[0][-1].weight.detach().clone()
    loss.backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in m.parameters())
    torch.optim.SGD(m.parameters(),lr=.01).step()
    assert not torch.equal(before,m.students[0][-1].weight)
    print(mode,w.tolist())
Path('checks.json').write_text(json.dumps(counts)+'\n')
