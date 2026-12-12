"""Check adaptive selection and mask reproducibility beyond the initial smoke test."""
from run import read,base,build_model,MixerConfig
import os,torch
torch.set_num_threads(1)
cfg=MixerConfig(**read(base/'runs/iemocap_O2_seed0/config.json')['model'])
def layer(mode):
    os.environ['AXIS_MODE']=mode
    torch.manual_seed(0)
    return build_model(cfg).blocks[0].modality
drop=layer('drop')
shuffle=layer('shuffle')
assert all(torch.equal(v,drop.state_dict()[k]) for k,v in shuffle.state_dict().items())
x=torch.randn(32,8,3,256)
a=torch.ones(32,8,3,dtype=torch.bool)
with torch.no_grad():
    drop.wide[0][-1].weight.normal_()
    shuffle.load_state_dict(drop.state_dict())
    drop.dropout.p=shuffle.dropout.p=0
    raw=shuffle(x,a,None)[0]
    drop.disable='all'
    original=drop(x,a,None)[0]
    drop.disable=''
    before=torch.get_rng_state()
    out=drop(x,a,None)[0]
    assert torch.equal(before,torch.get_rng_state())
    skipped=(out==original).flatten(1).all(1)
    assert skipped.any() and not skipped.all()
    torch.testing.assert_close(out[~skipped],(2*raw-original)[~skipped],atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(drop.eval()(x,a,None)[0],raw)
    tokens=layer('tokens').eval()
    tokens.load_state_dict(shuffle.state_dict(),strict=False)
    tokens.disable='selection'
    torch.testing.assert_close(tokens(x,a,None)[0],raw)
    tokens.disable=''
    assert not torch.equal(tokens(x,a,None)[0],raw)
print("Private RNG, locked masks, selector bypass and eval parity passed")
