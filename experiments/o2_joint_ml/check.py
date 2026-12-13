from run import *
torch.set_num_threads(1)
for ds in ('iemocap','meld'):
    c=MixerConfig(**read(base/'runs'/f'{ds}_O2_seed0/config.json')['model'])
    for mode in ('J0','J1','J2'):
        torch.manual_seed(0)
        os.environ['JOINT']=mode
        model=build_model(c).eval()
        if mode=='J0':
            ref=model.state_dict()
            continue
        for k,v in model.named_parameters():
            assert torch.equal(v,ref[k])
        t=model.blocks[0].temporal
        x=torch.randn(1,4,3,256,requires_grad=True)
        a=torch.ones(1,4,3,dtype=torch.bool)
        a[:,0,2]=False
        a[:,3]=False
        sp=torch.eye(2)[[0,1,0,1]].unsqueeze(0)
        y=t(x,a,sp)
        assert not y[~a].any()
        y[0,2,0].square().sum().backward()
        grad=x.grad.norm(dim=-1)
        assert not grad[~a].any() and grad[0,2,1]>0 and grad[0,1,0]>0
        assert bool(grad[0,1,1]>0)==(mode=='J1')
        assert bool(grad[0,0,1]>0)==(mode=='J1')
        assert all(p.grad is not None and p.grad.isfinite().all() for p in t.parameters())
        orig=t.qkv.weight.detach().clone()
        torch.optim.AdamW(t.parameters()).step()
        assert not torch.equal(orig,t.qkv.weight)
        x2=x.detach().clone()
        x2[:,2:]=0.
        torch.testing.assert_close(t(x,a,sp)[:,:2],t(x2,a,sp)[:,:2])
        print(ds,mode,sum(p.numel() for p in model.parameters()))
