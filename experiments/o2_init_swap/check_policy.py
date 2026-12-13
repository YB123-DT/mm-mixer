from run import *
from dialogue_mixer.swap import swap
os.environ['KD_MODE']='baseline'
torch.set_num_threads(1)
cfg=MixerConfig(**read(base/'runs/iemocap_O2_seed0/config.json')['model'])
for part in range(7,11):
    torch.manual_seed(0)
    a=argparse.Namespace(part=part)
    m=build_model(cfg)
    original={k:v.clone() for k,v in m.named_parameters()}
    rng=torch.get_rng_state()
    swap(m,cfg,a,build_model)
    assert torch.equal(rng,torch.get_rng_state())
    for n,x in m.named_parameters():
        if n not in a.transplanted:
            assert torch.equal(x,original[n])
        else:
            if part==7:
                assert torch.equal(x,torch.eye(3))
            if part==8:
                assert torch.all(x.diag().abs()*2>x.abs().sum(1))
            if part==9:
                assert torch.count_nonzero(x)==0
            if part==10:
                torch.testing.assert_close(x@x.T,torch.eye(3)/3)
    print(part,a.transplanted)
