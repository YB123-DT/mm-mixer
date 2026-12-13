"""First-generation O2 teacher temperature x KD weight grid on IEMOCAP."""
import json
import os
from pathlib import Path
import sys
import torch
import kd

GRID = {f'T{t:g}_A{a:g}': (t,a) for t in (.5,.75,1.,1.5,2.) for a in (.1,.3,.5,.7)}
BASE = 'T1_A0.3'


def prepare():
    cfg = kd.setup('iemocap',0)
    ids = cfg['train_dialogue_ids']
    assert not set(ids).intersection(cfg['test_dialogue_ids'])
    cache = torch.load('original/iemocap.pt',map_location='cpu',weights_only=False)
    meta = kd.read(Path('original/iemocap.json'))
    assert meta['cache']==kd.digest('original/iemocap.pt')
    assert list(cache)==ids
    assert meta['teachers']=={str(s):kd.digest(Path('base')/f'iemocap_O2_seed{s}'/'best_test.pt') for s in kd.SEEDS}
    # Raw probabilities saved in the original CPU replay, before averaging.
    p, _, y = torch.load('train_T3.pt',map_location='cpu',weights_only=True)
    assert p.shape == (5810,3,6)
    orig, labels = zip(*(cache[k] for k in ids))
    assert torch.equal(y,torch.cat(labels))
    torch.testing.assert_close(p.mean(1),torch.cat(orig))
    for j,s in enumerate(kd.SEEDS):
        solo=torch.load(f'source/s{s}/iemocap.pt',map_location='cpu',weights_only=False)
        torch.testing.assert_close(p[:,j],torch.cat([solo[k][0] for k in ids]))
    for name,(t,a) in GRID.items():
        if name==BASE:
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
        torch.save(bank,d/'iemocap.pt')
        info=dict(temperature=t,alpha=a,teachers=meta['teachers'],cache=kd.digest(d/'iemocap.pt'),
                  true_mass=q.gather(1,y[:,None]).mean().item(),replay=kd.digest('train_T3.pt'))
        (d/'iemocap.json').write_text(json.dumps(info))
    print('targets verified',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='prepare':
        prepare()
    else:
        action, name, seed=sys.argv[1:]
        kd.ALPHA=GRID[name][1]
        os.chdir('original' if name==BASE else name)
        kd.run(action,'iemocap',int(seed))
