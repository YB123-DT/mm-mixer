import torch,os,json,itertools
from pathlib import Path
from run import base,read,build_model,MixerConfig
from dialogue_mixer.surgery import intervene
torch.set_num_threads(1)
cfg=read(base/'runs/iemocap_O2_seed0/config.json')
counts={}
for mode in read(Path('plan.json')):
    os.environ['AXIS_MODE']=mode
    torch.manual_seed(1)
    model=build_model(MixerConfig(**cfg['model'])).eval()
    count=sum(p.numel() for p in model.parameters())
    assert count==cfg['parameter_count']+12
    counts[mode+'_iemocap']=count
    for b in model.blocks:
        m=b.modality
        a=torch.tensor(list(itertools.product([False,True],repeat=3)))[None]
        v=torch.randn(1,8,3,256)
        y,w=m(v,a,None)
        u=m.value(m.norm(v)*a[...,None])
        msg=u
        if mode!='linear':
            n=a.sum(-1,keepdim=True).clamp_min(1)[...,None]
            mu=u.sum(-2,keepdim=True)/n
            th=.25*(u.square().sum((-2,-1),keepdim=True)/(n*256)+1e-12).sqrt()
            msg=mu+(u-mu).sign()*((u-mu).abs()-th).relu()
        ref=(v+w@msg+w.diagonal(dim1=-2,dim2=-1)[...,None]*(u-msg))*a[...,None]
        torch.testing.assert_close(y,ref,atol=1e-6,rtol=1e-5)
        assert not y[~a].any()
        y.square().mean().backward()
        old=m.detail.detach().clone()
        p=m.mixer.weight
        diag=p.grad.diag().clone()
        r,h=torch.eye(6)[:2]
        intervene([(p,m.off,r,h-r)],mode)
        assert torch.equal(diag,p.grad.diag())
        torch.optim.AdamW(m.parameters()).step()
        assert torch.isfinite(m.detail).all() and (old!=m.detail).all()
print(counts)
Path('checks.json').write_text(json.dumps(counts)+'\n')
