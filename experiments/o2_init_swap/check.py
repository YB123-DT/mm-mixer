from run import *
from dialogue_mixer.swap import swap,group
os.environ['KD_MODE']='baseline'
torch.set_num_threads(1)
cfg=MixerConfig(**read(base/'runs/iemocap_O2_seed0/config.json')['model'])
torch.manual_seed(0)
ref=build_model(cfg).state_dict()
torch.manual_seed(1)
other=build_model(cfg).state_dict()
for part in range(7):
    torch.manual_seed(0)
    a=argparse.Namespace(donor=1,part=part)
    m=swap(build_model(cfg),cfg,a,build_model)
    for name,t in m.state_dict().items():
        assert torch.equal(t, other[name] if part and group(name)==part else ref[name])
    print(part,sum(a.transplanted.values()))
