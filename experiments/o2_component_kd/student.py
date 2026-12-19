"""Run the archived T1_A1 student with the exact CE ablation switches."""
import os,sys,json
from pathlib import Path
root=Path.cwd()
ds,axis,seed=sys.argv[1:]
seed=int(seed)
assert axis in ('no_m','no_l','no_d','fixed_gate')
os.environ['AXIS_MODE']=axis
arc=root.parent/'O2_KDHigh_20261213'/ds
sys.path[:0]=[str(root/'code'),str(root)]
import kd
import torch
torch.set_num_threads(1)
kd.ALPHA=1.
job=root/f'{ds}_{axis}_{seed}'
job.mkdir()
os.chdir(job)
for name in ['code','base','source_commit.txt',ds+'.pt',ds+'.json']:
    Path(name).symlink_to(root/'code' if name=='code' else arc/'T1_A1'/name)
meta=kd.read(Path(ds+'.json'))
assert meta['temperature']==meta['alpha']==1
for s in kd.SEEDS:
    assert kd.digest(arc/f'base/{ds}_O2_seed{s}/best_test.pt')==meta['teachers'][str(s)]
cfg=kd.read(Path(f'base/{ds}_O2_seed{seed}/config.json'))
assert cfg['model']['block_order']=='O2' and cfg['model']['causal']
for name,digest in cfg['source_sha256'].items():
    assert kd.digest(arc/'code/dialogue_mixer'/name)==digest
    if name!='model.py':assert kd.digest(Path('code/dialogue_mixer')/name)==digest
assert kd.digest(Path('code/dialogue_mixer/model.py'))==kd.digest(root.parent/'O2_ComponentLD_20261216/code/dialogue_mixer/model.py')
cfg['source_sha256']['model.py']=kd.digest(Path('code/dialogue_mixer/model.py'))
assert kd.digest(cfg['training']['pickle'])==cfg['pickle_sha256']
cfg['training']['axis_ablation']=axis
kd.setup=lambda d,s:cfg
def check(model):
    for name,t in model.named_parameters():
        skip={'no_l':('.temporal.',),'no_m':('.modality.',),'no_d':('.ffn.','.norm.'),'fixed_gate':('.temporal.gate.',)}[axis]
        inactive=any(k in name for k in skip) and (axis!='no_d' or name.split('.')[:3][-1] in ('norm','ffn'))
        assert (t.grad is None)==inactive,name
        if not inactive:assert torch.isfinite(t.grad).all()
    for b in model.blocks:
        assert b.reverse
        p=b.modality.value.weight if axis=='no_l' else b.temporal.qkv.weight
        assert p.grad.norm()>0
    old=p.detach().clone()
    torch.optim.AdamW(model.parameters(),lr=.001).step()
    assert not torch.equal(old,p)
kd.check=check
for mode in ['check','train','verify']:kd.run(mode,ds,seed)
Path('verified').touch()
