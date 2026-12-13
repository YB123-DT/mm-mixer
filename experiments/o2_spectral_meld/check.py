from run import *
from dialogue_mixer.spectral import rotation
torch.set_num_threads(1)
os.environ['KD_MODE']='baseline'
cfg=read(base/'runs/meld_O2_seed0/config.json')
c=MixerConfig(**cfg['model'])
ds=CSSDialogueDataset(cfg['training']['pickle'],'meld','train',dialogue_ids=cfg['train_dialogue_ids'][:2])
batch=collate_dialogues([ds[0],ds[1]])
batch['v'][:,0]=0.
for policy in ('P0','P1'):
    os.environ['POLICY']=policy
    torch.manual_seed(0)
    m=build_model(c).eval()
    if policy=='P0':
        rng=torch.get_rng_state()
        ref={k:v.clone() for k,v in m.state_dict().items()}
    assert torch.equal(torch.get_rng_state(),rng)
    for k,v in m.named_parameters():
        if '.mixer.' not in k:
            assert torch.equal(v,ref[k])
    out=m(batch)
    assert not out['available'][:,0,2].any()
    assert not out['hidden'][:,0,2].any()
    opt=torch.optim.AdamW(m.parameters(),lr=6.25e-5)
    out['logits'].square().mean().backward()
    for name,p in m.named_parameters():
        if '.mixer.' in name:
            assert p.grad is not None and p.grad.isfinite().all() and p.grad.norm()>0,name
    opt.step()
    for block in m.blocks:
        a=block.modality.mixer
        if policy!='P0':
            assert a.left.norm()>0
            q=a.base@rotation(a.left)
            torch.testing.assert_close(q.T@q,torch.eye(3))
    changed={**batch,'t':batch['t'].clone()}
    changed['t'][:,1:]=0.
    torch.testing.assert_close(m(batch)['logits'][:,0],m(changed)['logits'][:,0])
    print(policy,sum(p.numel() for p in m.parameters()))
