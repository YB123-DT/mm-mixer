from run import *
torch.set_num_threads(1)
os.environ['AXIS_MODE']='baseline'
cfg=read(base/'runs/iemocap_O2_seed0/config.json')
cfg=MixerConfig(**cfg['model'])
os.environ['EDGE_POLICY']='audio1'
m=build_model(cfg).eval()
os.environ['EDGE_POLICY']='baseline'
ref=build_model(cfg).eval()
ref.load_state_dict(m.state_dict())
with torch.no_grad():
    ref.blocks[1].modality.mixer.weight[[0,2],1]=0
x=torch.randn(3,8,3,256)
a=torch.rand(3,8,3)>.15
a[0]=True
for i in (0,1):
    y,r=m.blocks[i].modality(x,a,None)
    z,t=ref.blocks[i].modality(x,a,None)
    torch.testing.assert_close(y,z)
    assert torch.equal(r,t)
    y.square().mean().backward()
    g=m.blocks[i].modality.mixer.weight.grad
    assert (g==0).sum()==i*2 and g[1,1]!=0
Path('checks.json').write_text(json.dumps(dict(audio1=sum(p.numel() for p in m.parameters())))+'\n')
