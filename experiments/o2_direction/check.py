from run import *
torch.set_num_threads(1)
os.environ['AXIS_MODE']='baseline'
cfg=MixerConfig(**dict(read(base/'runs/iemocap_O2_seed0/config.json')['model'],causal=False))
models={}
for mode in ['bi','split']:
    torch.manual_seed(42)
    os.environ['DIRECTION']=mode
    models[mode]=build_model(cfg).eval()
for k,v in models['bi'].state_dict().items():
    assert torch.equal(v,models['split'].state_dict()[k])
counts={k:sum(p.numel() for p in m.parameters()) for k,m in models.items()}
assert counts==dict(bi=2608258,split=2609286)
x=torch.randn(2,6,3,256)
a=torch.ones(2,6,3,dtype=torch.bool)
a[1,3:]=False
a[1,:,2]=False
q=torch.eye(2)[torch.tensor([[0,1,0,1,0,1],[0,0,1,0,0,0]])]
for i in range(2):
    b=models['bi'].blocks[i].temporal
    f=models['split'].blocks[i].temporal
    y=f(x,a,q)
    assert torch.isfinite(y).all() and not y[~a].any()
    torch.testing.assert_close(f(x.masked_fill(~a[...,None],99),a,q),y)
    torch.testing.assert_close(y[0,-1],b(x,a,q)[0,-1])
    torch.testing.assert_close(y[1,2],b(x,a,q)[1,2])
    y.square().mean().backward()
    assert f.direction.weight.grad.isfinite().all() and (f.direction.weight.grad.norm(dim=1)>0).all()
    torch.optim.SGD(f.parameters(),lr=.1).step()
    assert f.direction.weight.abs().sum()>0
Path('checks.json').write_text(json.dumps(counts)+'\n')
