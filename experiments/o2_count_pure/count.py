"""Fixed nested pools and a bounded consensus stopping rule on train predictions."""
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
mask=torch.nn.functional.one_hot(labels,p.size(-1))
def rival(x):return (x-mask).argmax(-1)
def save(name,x,n):
    out=root/ds/name
    out.mkdir(parents=True)
    assert x.min()>=0
    torch.testing.assert_close(x.sum(1),torch.ones(len(x)))
    torch.save({k:(z,ref[k][1]) for k,z in zip(ref,x.split(lens))},out/(ds+'.pt'))
    (out/(ds+'.json')).write_text(json.dumps(dict(temperature=1.,alpha=1.,teachers={str(k):hashes[str(k)] for k in seeds[:n]},cache=kd.digest(out/(ds+'.pt')),method=name)))
for n in range(1,6):
    combos=list(itertools.combinations(range(5),n))
    m=torch.stack([p[list(c)].mean(0) for c in combos])
    full=p.mean(0)
    print(ds,n,'combinations',len(combos),'top1/rival change vs five, TV',*[round(float(t),5) for t in [(m.argmax(-1)!=full.argmax(-1)).float().mean(),(rival(m)!=rival(full)).float().mean(),(m-full).abs().sum(-1).mean()/2]])
    if n!=3:save(str(n),m[0],n)
# Two independent votes for the same rival and primary prediction are required to stop at 2.
# Otherwise use all five. Nested, fixed seed order. Never inspect test annotations.
agree=(rival(p[0])==rival(p[1]))&(p[0].argmax(1)==p[1].argmax(1))
print('early fraction',agree.float().mean().item(),'effective count',5-3*agree.float().mean().item())
for name,m in [('agreement',agree),('disagreement',~agree)]:
    print(name,'n',int(m.sum()),'rival change 2 to 5',float((rival(p[:2].mean(0))!=rival(full))[m].float().mean()))
save('stop',torch.where(agree[:,None],p[:2].mean(0),full),5)
