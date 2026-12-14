"""Run inside a dataset subdirectory. Only the training target changes."""
import json
from pathlib import Path
import sys

import torch
import kd


def prepare(ds):
    cfg = kd.setup(ds,0)
    src = Path('../../O2_KDHigh_20261213')/ds/'T1_A1'
    meta = kd.read(src/(ds+'.json'))
    assert meta['temperature']==meta['alpha']==1
    assert kd.digest(src/(ds+'.pt'))==meta['cache']
    assert set(meta['teachers'])==set(map(str,kd.SEEDS))
    for seed in kd.SEEDS:
        assert kd.digest(Path('base')/f'{ds}_O2_seed{seed}/best_test.pt')==meta['teachers'][str(seed)]
    old = torch.load(src/(ds+'.pt'),map_location='cpu',weights_only=False)
    assert list(old)==cfg['train_dialogue_ids'] and not set(old).intersection(cfg['test_dialogue_ids'])
    probs,labels = zip(*old.values())
    p,y = torch.cat(probs),torch.cat(labels)
    n,c = p.shape
    assert n=={'iemocap':5810,'meld':11098}[ds] and c==len(cfg['classes'])
    torch.testing.assert_close(p.sum(1),torch.ones(n))
    py=p.gather(1,y[:,None])
    q=((1-py)/(c-1)).expand_as(p).clone()
    q.scatter_(1,y[:,None],py)
    assert torch.equal(q.gather(1,y[:,None]),py) and q.min()>=0
    other=q[~torch.nn.functional.one_hot(y,c).bool()].view(n,c-1)
    assert torch.equal(other,other[:,0:1].expand_as(other))
    torch.testing.assert_close(q.sum(1),torch.ones(n))
    targets=dict(zip(old,zip(q.split(list(map(len,labels))),labels)))
    torch.save(targets,ds+'.pt')
    meta.update(source_cache=meta['cache'],cache=kd.digest(ds+'.pt'),method='uniform_non_target',
                n=n,classes=c,mean_py=py.mean().item(),mean_tv=(q-p).abs().sum(1).mean().item()/2,
                old_hits=int((p.argmax(1)==y).sum()),new_hits=int((q.argmax(1)==y).sum()),
                top_changed=int((q.argmax(1)!=p.argmax(1)).sum()))
    Path(ds+'.json').write_text(json.dumps(meta,indent=2))
    kd.run('check',ds,0)


if __name__=='__main__':
    ds,mode,seed=sys.argv[1:]
    kd.ALPHA=1.
    torch.set_num_threads(1)
    if mode=='prepare':
        prepare(ds)
    else:
        assert mode in ('train','verify')
        kd.run(mode,ds,int(seed))
