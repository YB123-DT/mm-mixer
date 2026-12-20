"""Verify cached teacher probabilities and run single-teacher students."""
from pathlib import Path
import torch,sys,os,json,itertools
root=Path.cwd()
ds,mode=sys.argv[1:3]
arc=root.parent/'O2_KDHigh_20261213'/ds
pool=root.parent/('O2_KDCountI_20261213' if ds=='iemocap' else 'O2_KDCount_20261213')
sys.path[:0]=[str(arc/'code'),str(arc)]
import kd
kd.ALPHA=1.
torch.set_num_threads(1)
def load(path):
    assert kd.digest(path/(ds+'.pt'))==kd.read(path/(ds+'.json'))['cache']
    return torch.load(path/(ds+'.pt'),weights_only=False,map_location='cpu')
if mode!='prepare':
    seed=int(sys.argv[3])
    src=root/ds/mode
    job=src/str(seed)
    job.mkdir()
    os.chdir(job)
    for k in ['base','code','source_commit.txt']:Path(k).symlink_to(arc/k)
    for k in [ds+'.pt',ds+'.json']:Path(k).symlink_to(src/k)
    for step in ['check','train','verify']:kd.run(step,ds,seed)
    Path('verified').touch()
    sys.exit()
ref=load(arc/'T1_A1')
labels=torch.cat([r[1] for r in ref.values()])
lens=[len(r[1]) for r in ref.values()]
seeds=[0,1,42,43,44]
hashes={}
arr=[]
for k in seeds:
    d=pool/f's{k}'
    z=load(d)
    assert list(z)==list(ref) and all(torch.equal(z[i][1],ref[i][1]) for i in ref)
    path=pool/'base'/f'{ds}_O2_seed{k}'
    hashes[str(k)]=kd.digest(path/'best_test.pt')
    assert kd.read(d/(ds+'.json'))['teachers'][str(k)]==hashes[str(k)]
    cfg=kd.read(path/'config.json')
    assert cfg['train_dialogue_ids']==list(ref) and not set(ref).intersection(cfg['test_dialogue_ids'])
    arr.append(torch.cat([r[0] for r in z.values()]))
p=torch.stack(arr)
torch.testing.assert_close(p[:3].mean(0),torch.cat([r[0] for r in ref.values()]),atol=2e-6,rtol=1e-5)
old=load(root.parent/'O2_CountPure1219'/ds/'1')
assert list(old)==list(ref)
torch.testing.assert_close(p[0],torch.cat([v[0] for v in old.values()]),atol=1e-7,rtol=0)
for k,x in zip(seeds,p):
    torch.testing.assert_close(x.sum(1),torch.ones(len(x)))
    assert x.min()>=0
    if k:
        out=root/ds/str(k)
        out.mkdir(parents=True)
        path=out/(ds+'.pt')
        torch.save({key:(v,ref[key][1]) for key,v in zip(ref,x.split(lens))},path)
        (out/(ds+'.json')).write_text(json.dumps(dict(temperature=1.,alpha=1.,teachers={str(k):hashes[str(k)]},cache=kd.digest(path),method='single')))
    y=labels
    print(ds,k,'peak WF1, train true probability, train entropy, train accuracy',
          kd.read(pool/'base'/f'{ds}_O2_seed{k}'/'best_test_metrics.json')['weighted_f1'],
          x[torch.arange(len(y)),y].mean().item(),-torch.special.xlogy(x,x).sum(1).mean().item(),(x.argmax(1)==y).float().mean().item())
