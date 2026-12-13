from run import *
torch.set_num_threads(1)
os.environ['AXIS_MODE']='baseline'
cfg=MixerConfig(**read(base/'runs/iemocap_O2_seed0/config.json')['model'])
counts={}
for mode in ['static','dynamic']:
    os.environ['HEAD_GATE']=mode
    torch.manual_seed(42)
    model=build_model(cfg)
    counts[mode]=sum(p.numel() for p in model.parameters())
    x=torch.randn(2,7,3,256)
    a=torch.ones(2,7,3,dtype=torch.bool)
    a[1,4:]=False
    a[1,:,2]=False
    q=torch.eye(2)[torch.tensor([[0,1,0,1,0,1,0],[1,1,0,0,0,0,0]])]
    for b in model.blocks:
        t=b.temporal
        torch.manual_seed(1)
        y=t(x,a,q)
        t.bypass=True
        torch.manual_seed(1)
        torch.testing.assert_close(y,t(x,a,q),atol=0,rtol=0)
        t.bypass=False
        y.square().mean().backward()
        torch.optim.SGD(t.parameters(),lr=1).step()
        assert t.short_bias.abs()>0
        if t.dynamic:
            assert t.change_weight.norm()>0
        t.eval()
        y=t(x,a,q)
        assert y.isfinite().all() and not y[~a].any()
        torch.testing.assert_close(t(x[:,:4],a[:,:4],q[:,:4]),y[:,:4])
        torch.testing.assert_close(t(x.masked_fill(~a[...,None],99),a,q),y)
        t.bypass=True
        torch.testing.assert_close(t(x,a,q)[:,0],y[:,0])
assert counts==dict(static=2608260,dynamic=2608772)
Path('checks.json').write_text(json.dumps(counts)+'\n')
