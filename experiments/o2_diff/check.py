from run import *
torch.set_num_threads(1)
torch.manual_seed(42)
os.environ['AXIS_MODE']='baseline'
cfg=MixerConfig(**read(base/'runs/iemocap_O2_seed0/config.json')['model'])
x=torch.randn(3,8,3,256,requires_grad=True)
a=torch.rand(3,8,3)>.25
a[0]=True
a[2,6:]=False
q=torch.eye(2)[torch.randint(2,(3,8))]
counts={}
for mode in read(Path('plan.json')):
    os.environ['EDGE_POLICY']=mode
    m=build_model(cfg).eval()
    counts[mode]=sum(p.numel() for p in m.parameters())
    for i,b in enumerate(m.blocks):
        f=b.modality
        y,r=f(x,a,None,q)
        with torch.no_grad():
            u=f.value(f.norm(x)*a.unsqueeze(-1))
            z=x+r@u
            if i:
                for j in range(3):
                    for t in range(8):
                        for src in ([1] if mode=='audio' else range(3)):
                            valid=a[j,:t,src]
                            if not (q[j,:t][valid]==q[j,t]).all(-1).any():
                                continue
                            for dst in range(3):
                                if dst!=src:
                                    z[j,t,dst]-=r[j,t,dst,src]*u[j,:t,src][valid].mean(0)
            torch.testing.assert_close(y,z*a.unsqueeze(-1))
            torch.testing.assert_close(y[:,:5],f(x[:,:5],a[:,:5],None,q[:,:5])[0])
        y.square().mean().backward()
        assert torch.isfinite(x.grad).all() and f.mixer.weight.grad.abs().min()>0
assert len(set(counts.values()))==1
Path('checks.json').write_text(json.dumps(counts)+'\n')
