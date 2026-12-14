"""Fixed 3:1:1 teacher weighting vs matched target-class probability on train only."""
import json
import os
from pathlib import Path
import sys
import torch

ROOT = Path.cwd()
DS, MODE, TOKEN = sys.argv[1:]
BASE = ROOT.parent/'O2_KDHigh_20261213'/DS
MODES = ('vote','mass')
SEEDS = (0,1,42)


def targets(p,y):
    assert p.shape[1]==3 and torch.isfinite(p).all() and p.min()>=0
    torch.testing.assert_close(p.sum(-1),torch.ones_like(p[:,:,0]))
    correct = p.argmax(-1)==y[:,None]
    keep = correct.sum(1)==1
    avg = p.mean(1)
    q = avg.clone()
    q[keep] = (p[keep]*(1+2*correct[keep,None].transpose(1,2))).sum(1)/5
    mask = torch.nn.functional.one_hot(y,avg.shape[-1]).bool()
    other = avg.masked_fill(mask,0.)
    ratio = other/other.sum(1,keepdim=True).clamp_min(1e-12)
    control = avg.clone()
    control[keep] = (ratio*(1-q[mask][:,None]))[keep]
    control[mask] = q[mask]
    assert torch.equal(q[mask],control[mask])
    for v in (q,control):
        assert torch.equal(v[~keep],avg[~keep]) and v.min()>=0
        torch.testing.assert_close(v.sum(1),torch.ones(len(y)))
    alt = control.masked_fill(mask,0.)[keep]
    torch.testing.assert_close(alt/alt.sum(1,keepdim=True),ratio[keep])
    info = dict(n=len(y),changed=int(keep.sum()),before=float(avg[mask][keep].mean()),
                after=float(q[mask][keep].mean()),lowered=int(((q[mask]<avg[mask])&keep).sum()),
                tv=float((q-control).abs().sum(1)[keep].mean()/2))
    (ROOT/f'{DS}.json').write_text(json.dumps(info,indent=2,allow_nan=False))
    print(info)
    return zip(MODES,(q,control))


def css():
    sys.path.insert(0,str(BASE/'code'))
    from . import kd
    kd.ALPHA=1.
    if MODE!='prepare':
        os.chdir(ROOT/DS/MODE)
        kd.run('train',DS,int(TOKEN))
        return
    src=BASE/'T1_A1'
    meta=kd.read(src/f'{DS}.json')
    assert kd.digest(src/f'{DS}.pt')==meta['cache']
    assert kd.digest(BASE/'train_T3.pt')==meta['replay']
    bank=torch.load(src/f'{DS}.pt',map_location='cpu',weights_only=False)
    orig,labels=zip(*bank.values())
    replay=torch.load(BASE/'train_T3.pt',map_location='cpu',weights_only=True)
    p=replay['p'] if DS=='meld' else replay[0]
    y=torch.cat(labels)
    assert torch.equal(y,replay['y'] if DS=='meld' else replay[2])
    torch.testing.assert_close(p.mean(1),torch.cat(orig))
    for mode,q in targets(p,y):
        d=ROOT/DS/mode
        (d/'runs').mkdir(parents=True)
        for key in ('code','base','source_commit.txt'):
            (d/key).symlink_to(BASE/key)
        data=dict(zip(bank,zip(q.split(list(map(len,labels))),labels)))
        torch.save(data,d/f'{DS}.pt')
        (d/f'{DS}.json').write_text(json.dumps(dict(meta,mode=mode,cache=kd.digest(d/f'{DS}.pt'))))
        os.chdir(d)
        kd.run('check',DS,0)


def m3():
    from experiments.o2_m3ed.run import load,cache,fit,O2
    base=ROOT.parent/'O2_M3ED_20261213'/DS
    cfg=json.loads((base/'config.json').read_text())
    root=Path('/data2/yb/datasets/M3ED/official')
    data=load(root,root/cfg['pickle'])
    if MODE=='prepare':
        teachers=[]
        for s in SEEDS:
            net=O2('m3ed_is10' if DS=='f1' else 'm3ed')
            net.load_state_dict(torch.load(base/f'ce_{s}/best.pt',map_location='cpu',weights_only=True))
            teachers.append(net.eval())
        train=data['train']
        ps=cache(teachers,train,'cpu')
        y=[r[-1] for r in train.values()]
        for mode,q in targets(torch.cat(list(ps.values()),1).transpose(0,1),torch.cat(y)):
            d=ROOT/DS/mode
            d.mkdir(parents=True)
            torch.save(dict(zip(train,q.unsqueeze(0).split(list(map(len,y)),1))),d/'targets.pt')
    else:
        d=ROOT/DS/MODE
        target=torch.load(d/'targets.pt',weights_only=True)
        assert list(target)==list(data['train'])
        dest=d/TOKEN
        dest.mkdir()
        cfg.update(seed=int(TOKEN),mode=MODE,gpu=os.environ['CUDA_VISIBLE_DEVICES'])
        (dest/'config.json').write_text(json.dumps(cfg,indent=2))
        fit(data,target,int(TOKEN),'cuda',50,dest)


if __name__=='__main__':
    assert DS in ('iemocap','meld','f1','f4') and MODE in (*MODES,'prepare')
    (m3 if DS.startswith('f') else css)()
