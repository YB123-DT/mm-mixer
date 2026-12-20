"""Use one trajectory (seed 0) and no human or peer supervision."""
import sys,os
from pathlib import Path
import torch
from zkd import ROOT, BASE, read, write, digest
torch.set_num_threads(1)
def prepare(ds):
    ie=ds=='iemocap'
    source=BASE/('O2_KDStage_20261214' if ie else 'O2_KDStageCross_20261214')
    pre='' if ie else ds+'_'
    audit=read(source/(pre+'audit.json'))
    stages=[]; hashes=[]
    for pct in [10,20,40,60,100]:
        e=str(pct if ie else pct//2)
        path=source/(pre+'logits'+e+'.pt')
        hashes.append(digest(path))
        assert hashes[-1]==audit[e]['logits_sha256']
        raw=torch.load(path,weights_only=True)
        labels=torch.load(source/((pre or 'kd')+e+'.pt'),weights_only=True)
        if not stages:
            keys=list(labels)
            ys=[v[1] for v in labels.values()]
        assert list(raw)==list(labels)==keys
        assert all(torch.equal(a,labels[k][1]) for k,a in zip(keys,ys))
        stages.append(torch.cat([(raw[k][0] if ie else raw[k])[0] for k in keys]).double())
    y=torch.cat(ys)
    z=torch.stack(stages)
    p=z.softmax(-1)
    gold=torch.nn.functional.one_hot(y,p.shape[-1]).bool()
    r=z.masked_fill(gold,-torch.inf).softmax(-1)
    vote=torch.nn.functional.one_hot(r.argmax(-1),p.shape[-1]).double().mean(0)
    def keep(v):
        return torch.where(gold,p[-1],v*(1-p[-1][gold][:,None]))
    targets=[p[-1],p.mean(0),keep(r.mean(0)),keep(vote)]
    if ds=='f4':
        from experiments.o2_m3ed import run
        cfg=read(BASE/'O2_M3ED_F4Peak_20261214/peak1.0_0/config.json')
        rows=run.load(Path('/data2/yb/datasets/M3ED/official'),Path('/data2/yb/datasets/M3ED/official')/cfg['pickle'])['train']
        assert keys==list(rows) and all(torch.equal(rows[k][-1],v) for k,v in zip(keys,ys))
    for j,q in enumerate(targets):
        if j>=2:torch.testing.assert_close(q[gold],p[-1][gold])
        q=q.float()
        assert q.min()>=0 and torch.isfinite(q).all()
        torch.testing.assert_close(q.sum(1),torch.ones(len(y)))
        t=torch.randn_like(q,requires_grad=True)
        torch.nn.functional.kl_div(t.log_softmax(1),q,reduction='batchmean').backward()
        torch.testing.assert_close(t.grad,(t.softmax(1)-q)/len(y))
        data={k:(v[None] if ds=='f4' else (v,label)) for k,v,label in zip(keys,q.split(list(map(len,ys))),ys)}
        dest=ROOT/f'{ds}_P{j}.pt'
        torch.save(data,dest)
        write(dest.with_suffix('.json'),dict(cache=digest(dest),source=hashes,teacher=0,alpha=1.,temperature=1.,n=len(y),variant=j))
        print(ds,j,len(y),torch.special.entr(q).sum(1).mean().item())

def train(ds,group,s):
    if ds=='f4':
        import zkd
        zkd.train(ds,group,s)
        return
    arc=BASE/'O2_KDHigh_20261213'/ds
    sys.path[:0]=[str(arc/'code'),str(arc)]
    import kd
    kd.ALPHA=1.
    job=ROOT/f'{ds}_{group}_{s}'
    job.mkdir()
    os.chdir(job)
    for k in ['base','code','source_commit.txt']:Path(k).symlink_to(arc/k)
    for ext in ['.json','.pt']:Path(ds+ext).symlink_to(ROOT/(ds+'_'+group+ext))
    write('job.json',dict(seed=s,group=group,uuid=os.environ['CUDA_VISIBLE_DEVICES'],source=digest(Path(__file__))))
    for mode in ['check','train','verify']:kd.run(mode,ds,s)
    b=read(Path(f'runs/{ds}_O2_seed{s}/best_test_metrics.json'))
    write('verified.json',dict(epoch=b['epoch'],peak=100*b['weighted_f1']))
if sys.argv[1]=='prepare':
    for ds in ['iemocap','meld','f4']:prepare(ds)
else:train(sys.argv[1],sys.argv[2],int(sys.argv[3]))
