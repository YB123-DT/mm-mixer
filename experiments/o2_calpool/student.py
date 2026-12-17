"""Run the archived O2 student protocol with a frozen LOMO target."""
import sys, os, json
from pathlib import Path
import torch

root=Path.cwd()
base=root.parent
sys.path.insert(0,str(base/'O2_ThreeViews_20261215'))
from three import RAW, digest, save
torch.set_num_threads(1)
name,mode,s=sys.argv[1:]
seed=int(s)
assert mode in ('linear','prior','poe') and seed in (0,1,42)
ds='meld' if name.startswith('meld') else name
file=root/f'{name}_{mode}.pt'
meta=json.loads(file.with_suffix('.json').read_text())
assert digest(file)==meta['cache'] and meta['method']==mode
job=root/f'{name}_{mode}_{seed}'
torch.zeros(1,device='cuda').cpu()
job.mkdir()
os.chdir(job)
save('job.json',dict(seed=seed,code=digest(__file__),gpu=os.environ['CUDA_VISIBLE_DEVICES'],targets=meta))
if ds in ('f1','f4'):
    from experiments.o2_m3ed import run
    source=base/'O2_M3ED_20261213'/ds
    cfg=json.loads((source/'config.json').read_text())
    assert digest(RAW/cfg['pickle'])==cfg['sha256']
    data=run.load(RAW,RAW/cfg['pickle'])
    bank=torch.load(file,map_location='cpu',weights_only=False)
    assert list(bank)==list(data['train'])
    assert all(torch.equal(y,data['train'][k][-1]) for k,(p,y) in bank.items())
    target={k:p[None] for k,(p,y) in bank.items()}
    cfg.update(seed=seed,targets=meta)
    save('config.json',cfg)
    model=run.fit(data,target,seed,'cuda',cfg['epochs'],job,lr=cfg['lr'],dropout=cfg['dropout'],batch_size=cfg['batch_size'])
    result=json.loads(Path('metrics.json').read_text())
    assert result['selection']=='val_wf1' and len(result['val'])==cfg['epochs']
    assert result['val'][result['epoch']-1]['wf1']==max(r['wf1'] for r in result['val'])
    assert run.score(model.cpu(),data['test'],'cpu')==result['test']
else:
    source=base/'O2_KDHigh_20261213'/ds
    sys.path[:0]=[str(source/'code'),str(source)]
    import kd
    for path in ('base','code','source_commit.txt'):
        Path(path).symlink_to(source/path)
    Path(ds+'.pt').symlink_to(file)
    save(ds+'.json',meta)
    kd.ALPHA=1.
    if not seed:
        kd.run('check',ds,seed)
    kd.run('train',ds,seed)
    kd.run('verify',ds,seed)
Path('verified').touch()
