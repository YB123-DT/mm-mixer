"""First-generation O2 teacher temperature x KD weight grid on IEMOCAP or MELD."""
import json
import os
from pathlib import Path
import sys
import torch
import kd

DS = os.environ.get('GRID_DATASET', 'iemocap')
assert DS in ('iemocap', 'meld')
EXTEND = os.environ.get('GRID_EXTEND') == '1'
WEIGHTS = (.1,.3,.5,.7) + ((.8,.9,1.) if EXTEND else ())
GRID = {f'T{t:g}_A{a:g}': (t,a) for t in (.5,.75,1.,1.5,2.) for a in WEIGHTS}
BASE = 'T1_A0.3'


def reused(name):
    return name == BASE or (EXTEND and DS == 'iemocap' and GRID[name][1] <= .7)


def folder(name):
    if name == BASE:
        return Path('original')
    return Path('previous')/name if reused(name) else Path(name)


def prepare():
    cfg = kd.setup(DS,0)
    ids = cfg['train_dialogue_ids']
    assert not set(ids).intersection(cfg['test_dialogue_ids'])
    cache = torch.load(f'original/{DS}.pt',map_location='cpu',weights_only=False)
    meta = kd.read(Path(f'original/{DS}.json'))
    assert meta['cache']==kd.digest(f'original/{DS}.pt')
    assert list(cache)==ids
    assert meta['teachers']=={str(s):kd.digest(Path('base')/f'{DS}_O2_seed{s}'/'best_test.pt') for s in kd.SEEDS}
    # Raw probabilities saved in the original CPU replay, before averaging.
    replay = torch.load('train_T3.pt',map_location='cpu',weights_only=True)
    if DS == 'meld':
        p,y = replay['p'],replay['y']
        assert p.shape == (11098,3,7)
    else:
        p,_,y = replay
        assert p.shape == (5810,3,6)
    orig, labels = zip(*(cache[k] for k in ids))
    assert torch.equal(y,torch.cat(labels))
    torch.testing.assert_close(p.mean(1),torch.cat(orig))
    for j,s in enumerate(kd.SEEDS):
        solo=torch.load(f'source/s{s}/{DS}.pt',map_location='cpu',weights_only=False)
        torch.testing.assert_close(p[:,j],torch.cat([solo[k][0] for k in ids]))
    for name,(t,a) in GRID.items():
        if reused(name):
            continue
        d=Path(name)
        (d/'runs').mkdir(parents=True)
        for key in ('base','code','source_commit.txt'):
            (d/key).symlink_to('../'+key)
        if t==1:
            q=torch.cat(orig)
        else:
            q=(p.double().clamp_min(1e-30).log()/t).softmax(-1).mean(1).float()
        torch.testing.assert_close(q.sum(1),torch.ones(len(y)))
        assert q.isfinite().all() and q.min()>=0
        bank={k:(x.clone(),v.clone()) for k,x,v in zip(ids,q.split([len(v) for v in labels]),labels)}
        torch.save(bank,d/f'{DS}.pt')
        info=dict(temperature=t,alpha=a,teachers=meta['teachers'],cache=kd.digest(d/f'{DS}.pt'),
                  true_mass=q.gather(1,y[:,None]).mean().item(),replay=kd.digest('train_T3.pt'))
        (d/f'{DS}.json').write_text(json.dumps(info))
    print('targets verified',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='prepare':
        prepare()
    else:
        action, name, seed=sys.argv[1:]
        kd.ALPHA=GRID[name][1]
        os.chdir(folder(name))
        kd.run(action,DS,int(seed))
