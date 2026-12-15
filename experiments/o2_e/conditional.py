"""Separate teacher confidence from conditional rival probabilities."""
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
MODES = ('all','gate','random')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def targets(p, y, ds):
    mean = p.mean(1)
    mask = torch.nn.functional.one_hot(y,mean.size(-1)).bool()
    other = p.double().masked_fill(mask[:,None],0)
    assert (other.sum(2)>0).all()
    normalized = other / other.sum(2,keepdim=True)
    r = mean.masked_fill(mask,0).double().sum(1)
    q = torch.where(mask,mean,(normalized.mean(1)*r[:,None]).float())
    votes = torch.nn.functional.one_hot(other.argmax(2),mean.size(-1)).sum(1)
    two = votes.max(1).values==2
    old = mean.masked_fill(mask,0).argmax(1)
    selected = two & (old!=votes.argmax(1))
    assert selected.sum()=={'iemocap':256,'f4':915}[ds]
    control = torch.zeros_like(two)
    generator = torch.Generator().manual_seed(20261214)
    distances = []
    for label in y.unique():
        pool = two & ~selected & (y==label)
        ids = torch.where(selected & (y==label))[0]
        for i in ids[torch.randperm(len(ids),generator=generator)]:
            choices = torch.where(pool)[0]
            near = choices[(r[choices]-r[i]).abs().topk(min(3,len(choices)),largest=False).indices]
            j = near[torch.randint(len(near),(),generator=generator)]
            control[j] = True
            pool[j] = False
            distances.append(float(abs(r[i]-r[j])))
    assert not (control & selected).any()
    assert torch.equal(y[control].bincount(),y[selected].bincount())
    for mode,chosen in zip(MODES,(torch.ones_like(two),selected,control)):
        t = torch.where(chosen[:,None],q,mean)
        torch.testing.assert_close(t.sum(1),torch.ones(len(y)))
        assert torch.equal(t[mask],mean[mask]) and t.min()>=0 and torch.equal(t[~chosen],mean[~chosen])
        new = t.masked_fill(mask,0).argmax(1)
        tv = (t-mean).abs().sum(1)/2
        info = dict(method=mode,n=len(y),selected=int(chosen.sum()),flips=int((new!=old).sum()),
                    restored=int((selected & (new==votes.argmax(1))).sum()),
                    lost=int((two & ~selected & (new!=votes.argmax(1))).sum()),
                    tv=float(tv.mean()),subset_tv=float(tv[chosen].mean()),mass=float(r[chosen].mean()),
                    match_mae=sum(distances)/len(distances),random_seed=20261214)
        print(ds,info,flush=True)
        yield mode,t,info


def prepare(target_fn=targets, datasets=None, source=None):
    from agreement import inputs
    for ds,p,y,_ in (inputs if source is None else source)():
        if datasets is not None and ds not in datasets:
            continue
        src = ROOT.parent/'O2_KDHigh_20261213'/ds/'T1_A1'
        if ds in ('iemocap','meld'):
            orig = torch.load(src/f'{ds}.pt',weights_only=False)
            torch.testing.assert_close(p.mean(1),torch.cat([a for a,b in orig.values()]),atol=0,rtol=0)
            lengths = [len(b) for a,b in orig.values()]
        else:
            orig = torch.load(ROOT.parent/'O2_M3E_20261214/f4.pt',weights_only=True)
            lengths = [v.shape[1] for v in orig.values()]
        for mode,q,info in target_fn(p,y,ds):
            d = ROOT/f'{ds}_{mode}'
            d.mkdir()
            if ds in ('iemocap','meld'):
                info.update(json.loads((src/f'{ds}.json').read_text()))
                info['source_cache'] = info['cache']
                data = dict(zip(orig,zip(q.split(lengths),y.split(lengths))))
            else:
                data = dict(zip(orig,q.unsqueeze(0).split(lengths,1)))
            torch.save(data,d/f'{ds}.pt')
            info['cache'] = digest(d/f'{ds}.pt')
            (d/f'{ds}.json').write_text(json.dumps(info,indent=2))
            for s in (0,1,42):
                job = ROOT/f'{ds}_{mode}_{s}'
                job.mkdir()
                if ds in ('iemocap','meld'):
                    for key in ('base','code','source_commit.txt'):
                        (job/key).symlink_to(src.parent/key)
                    (job/'runs').mkdir()
                for ext in ('json','pt'):
                    key = f'{ds}.{ext}'
                    (job/key).symlink_to(d/key)
                (job/'ready').touch()
    (ROOT/'prep_done').touch()


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1:] == ['prepare']:
        prepare()
    else:
        ds,mode,s,task = sys.argv[1:]
        info = json.loads(Path(ds+'.json').read_text())
        assert mode==info['method'] and digest(Path(ds+'.pt'))==info['cache']
        if ds in ('iemocap','meld'):
            import kd
            kd.ALPHA = 1.
            kd.run(task,ds,int(s))
        else:
            import m3
            assert task=='train' and ds=='f4'
            cfg=m3.read(ROOT.parent/f'O2_M3ED_F4Peak_20261214/peak1.0_{s}/config.json')
            cfg['conditional']=info
            root=Path('/data2/yb/datasets/M3ED/official')
            data=m3.run.load(root,root/cfg['pickle'])
            m3.train(ds,mode,int(s),cfg,data,Path.cwd(),torch.load('f4.pt',weights_only=True))
