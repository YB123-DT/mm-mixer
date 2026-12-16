import sys, os, argparse, json
from pathlib import Path
root=Path.cwd()
ds=sys.argv[1]
assert ds in ('iemocap','meld')
name='meldB' if ds=='meld' else ds
src=root.parent/'O2_KDHigh_20261213'/ds
extra=root.parent/('O2_KDCountI_20261213' if ds=='iemocap' else 'O2_KDCount_20261213')
sys.path[:0]=[str(src/'code'),str(src)]
import kd
kd.torch.set_num_threads(1)
folder=root/f'{ds}_extra'
folder.mkdir(exist_ok=True)
os.chdir(folder)
seeds=(0,1,42,43,44,45)
for f in ('code','source_commit.txt'):
    if not Path(f).exists():
        Path(f).symlink_to(src/f)
Path('base').mkdir(exist_ok=True)
for seed in seeds[:-1]:
    p=Path('base')/f'{ds}_O2_seed{seed}'
    if not p.exists():
        p.symlink_to((src if seed in seeds[:3] else extra)/p)
cfg=kd.setup(ds,0)
for seed in seeds[:-1]:
    other=kd.setup(ds,seed)
    for key in ('model','classes','train_dialogue_ids','test_dialogue_ids','pickle_sha256'):
        assert other[key]==cfg[key],key
    for key in ('lr','epochs','batch_size'):
        assert other['training'][key]==cfg['training'][key]
dest=Path('base')/f'{ds}_O2_seed45'
if not dest.exists():
    args=dict(cfg['training'],seed=45,output=str(dest.resolve()))
    kd.train.run_training(argparse.Namespace(**args),kd.train.MixerConfig(**cfg['model']))
assert len(kd.read(dest/'history.json'))==cfg['training']['epochs']
model=kd.reload_model(cfg,dest/'best_test.pt')
assert kd.train.evaluate(model,kd.loader(cfg,'test'),'cpu')==kd.read(dest/'best_test_predictions.json')
if not Path(ds+'.json').exists():
    kd.cache(ds,seeds)
meta=kd.read(Path(ds+'.json'))
assert len(set(meta['teachers'].values()))==6
assert list(meta['teachers'].values())[:3]==kd.read(root.parent/'O2_LOMOSix_20261216'/f'{name}_brier.json')['teachers']['tav']
meta.update(weights=[1/6]*6,alpha=1.,temperature=1.,method='six',teacher_seeds=seeds)
target=root/f'{name}_six.pt'
if not target.exists():
    target.symlink_to(folder/(ds+'.pt'))
assert kd.digest(target)==meta['cache']
target.with_suffix('.json').write_text(json.dumps(meta,indent=2))
Path('verified').touch()
