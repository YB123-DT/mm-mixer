from run import *
from dialogue_mixer.spectral import Relaxed,RADII
from dialogue_mixer.strict import Spectral
torch.set_num_threads(1)
os.environ['KD_MODE']='baseline'
cfg=read(base/'runs/iemocap_O2_seed0/config.json')
c=MixerConfig(**cfg['model'])
ds=CSSDialogueDataset(cfg['training']['pickle'],'iemocap','train',dialogue_ids=cfg['train_dialogue_ids'][:2])
batch=collate_dialogues([ds[0],ds[1]])
batch['v'][:,0]=0.
for policy,radius in RADII.items():
    os.environ['POLICY']=policy
    torch.manual_seed(0)
    m=build_model(c).eval()
    out=m(batch)
    assert not out['hidden'][:,0,2].any()
    opt=torch.optim.AdamW(m.parameters(),lr=.0003)
    out['logits'].square().mean().backward()
    for block in m.blocks:
        a=block.modality.mixer
        b=Spectral(c.dim,'P1')
        b.base.copy_(a.base)
        torch.testing.assert_close(a(None),b(None),rtol=0,atol=0)
        for p in a.parameters():
            assert p.grad.isfinite().all() and p.grad.norm()>0
    opt.step()
    for block in m.blocks:
        a=block.modality.mixer
        assert a.stretch.norm()>0 and a.left.norm()>0
        with torch.no_grad():
            a.stretch.mul_(10000)
            assert (torch.linalg.svdvals(a(None))*3**.5-1).norm()<=radius+1e-6
    print(policy,sum(p.numel() for p in m.parameters()))
