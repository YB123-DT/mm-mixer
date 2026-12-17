"""Use the original O2 cache and checkpoint loader on biggpu."""
import os,sys,json
from pathlib import Path
import torch
import torch.nn.functional as F
root=Path.cwd()
arc=root.parent/'O2_KDHigh_20261213/iemocap'
sys.path[:0]=[str(arc/'code'),str(arc)]
import kd
torch.set_num_threads(1)
kd.ALPHA=1.
if sys.argv[1]=='student':
    seed=int(sys.argv[2])
    job=root/str(seed)
    job.mkdir()
    os.chdir(job)
    for key in ['base','code','source_commit.txt']:
        Path(key).symlink_to(arc/key)
    for key in ['iemocap.pt','iemocap.json']:
        Path(key).symlink_to(root/key)
    for mode in ['check','train','verify']:
        kd.run(mode,'iemocap',seed)
    Path('verified').touch()
    sys.exit()
os.chdir(arc)
cfg=kd.setup('iemocap',0)
old=kd.read(arc/'T1_A1/iemocap.json')
assert cfg['model']['causal'] and old['cache']==kd.digest(arc/'T1_A1/iemocap.pt')
bank=torch.load(arc/'T1_A1/iemocap.pt',weights_only=False,map_location='cpu')
models=[]
for s in kd.SEEDS:
    path=arc/f'base/iemocap_O2_seed{s}/best_test.pt'
    assert kd.digest(path)==old['teachers'][str(s)]
    models.append(kd.reload_model(cfg,path))
fields=['t','a','v','qmask','umask']
@torch.no_grad()
def predict(b):
    return torch.stack([m(b)['logits'].softmax(-1)[b['umask']] for m in models])
def rivals(p,y):
    r=p.double()*(1-F.one_hot(y,6))
    assert (r.sum(-1)>0).all()
    return r/r.sum(-1,True)
def score(p,q,y,keep):
    a,b=rivals(p,y)[keep],rivals(q,y)[keep]
    mid=(a+b)/2
    def h(x):return -torch.special.xlogy(x,x).sum(-1)
    def gap(x):return -x.topk(2).values.diff(dim=1).mean().item()
    return dict(n=len(a),flip=100*(a.argmax(1)!=b.argmax(1)).double().mean().item(),
                js=(h(mid)-(h(a)+h(b))/2).mean().item(),full_gap=gap(a),other_gap=gap(b),
                full_entropy=h(a).mean().item(),other_entropy=h(b).mean().item())
data={}
targets={}
for split in ('train','test'):
    chunks=[]
    for b in kd.loader(cfg,split):
        valid=b['umask']
        full=predict(b)
        single=predict({k:b[k][valid].unsqueeze(1) for k in fields})
        first=torch.where(valid)[1]==0
        torch.testing.assert_close(full[:,first],single[:,first],atol=2e-6,rtol=1e-5)
        y=b['labels'][valid]
        chunks.append((full,single,y,first))
        if split=='train':
            probs,labels=zip(*(bank[k] for k in b['dialogue_ids']))
            assert torch.equal(torch.cat(labels),y)
            q=torch.cat(probs)
            torch.testing.assert_close(full.mean(0),q,atol=2e-6,rtol=1e-5)
            a=q.gather(1,y[:,None])
            new=((1-a)*rivals(single.mean(0),y)).float().scatter(1,y[:,None],a)
            assert torch.equal(a,new.gather(1,y[:,None])) and new.min()>=0
            torch.testing.assert_close(new.sum(1),torch.ones(len(y)))
            targets.update(zip(b['dialogue_ids'],zip(new.split(list(map(len,labels))),labels)))
    full,single,y,first=[torch.cat(col,int(j<2)) for j,col in enumerate(zip(*chunks))]
    data[split]=(full,single,y,first)
assert list(targets)==list(bank)
torch.save(targets,root/'iemocap.pt')
(root/'iemocap.json').write_text(json.dumps(dict(alpha=1.,temperature=1.,teachers=old['teachers'],cache=kd.digest(root/'iemocap.pt'),source=old['cache'],control='current only rivals')))
torch.save(data,root/'diag.pt')
print('verified',flush=True)
