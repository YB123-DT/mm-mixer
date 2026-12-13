from run import *
torch.set_num_threads(1)
os.environ['AXIS_MODE']='baseline'
cfg=MixerConfig(**read(base/'runs/iemocap_O2_seed0/config.json')['model'])
counts={}
x=torch.randn(2,7,3,256)
a=torch.ones(2,7,3,dtype=torch.bool)
a[1,5:]=False
a[1,:,2]=False
q=torch.eye(2)[torch.tensor([[0,1,0,1,0,1,0],[1,1,0,0,0,0,0]])]
for mode in read(Path('plan.json')):
    os.environ['RELATION_MODE']=mode
    torch.manual_seed(42)
    model=build_model(cfg)
    counts[mode]=sum(p.numel() for p in model.parameters())
    assert counts[mode]==2608258+32768
    if mode=='inter':
        ref=model.state_dict()
        ref={k:v.clone() for k,v in ref.items()}
    else:
        assert all(torch.equal(v,ref[k]) for k,v in model.state_dict().items())
    assert model.blocks[0].temporal.relation_mode is None
    t=model.blocks[1].temporal
    torch.manual_seed(1)
    y=t(x,a,q)
    t.bypass=True
    torch.manual_seed(1)
    torch.testing.assert_close(y,t(x,a,q),atol=0,rtol=0)
    t.bypass=False
    opt=torch.optim.SGD(t.parameters(),lr=1)
    for step in range(2):
        opt.zero_grad()
        t(x,a,q).square().mean().backward()
        opt.step()
        for branch in t.relation:
            assert branch[-1].weight.norm()>0
            if step:
                assert branch[0].weight.grad.norm()>0
    t.eval()
    y=t(x,a,q)
    assert y.isfinite().all() and not y[~a].any()
    torch.testing.assert_close(t(x[:,:4],a[:,:4],q[:,:4]),y[:,:4])
    torch.testing.assert_close(t(x.masked_fill(~a[...,None],99),a,q),y)
    t.bypass=True
    torch.testing.assert_close(t(x,a,q)[:,0],y[:,0])
    t.bypass=False
    seen=[]
    handles=[b.register_forward_pre_hook(lambda m,z:seen.append(z[0])) for b in t.relation]
    t(x,a,q)
    norm=t.norm(x)[0,:,0]
    for index,j in [(0,1)]:
        expected=norm[j]-norm[0]
        torch.testing.assert_close(seen[index][0,j],expected)
    # No previous other speaker: this branch must be a no-op.
    t.bypass=True
    torch.testing.assert_close(t(x,a,q)[1,:2],y[1,:2])
    for h in handles:
        h.remove()
Path('checks.json').write_text(json.dumps(counts)+'\n')
