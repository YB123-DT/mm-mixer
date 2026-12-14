"""Train-only projection onto q[y] >= q[c] for each competing class."""
import json
from pathlib import Path
import sys

import torch
import kd


def project(p,y):
    # Pool the largest rivals until the next one no longer exceeds the pool mean.
    idx=torch.arange(len(y))
    other=p.clone()
    other[idx,y]=-1
    t=p[idx,y].clone()
    for n,v in enumerate(other.sort(descending=True).values[:,:-1].unbind(1),2):
        t=t+(v-t).clamp_min(0)/n
    q=p.minimum(t[:,None])
    q[idx,y]=t
    return q


def prepare(ds):
    cfg=kd.setup(ds,0)
    src=Path('../../O2_KDHigh_20261213')/ds
    meta=kd.read(src/'T1_A1'/(ds+'.json'))
    assert meta['temperature']==meta['alpha']==1
    for s in kd.SEEDS:
        assert kd.digest(Path('base')/f'{ds}_O2_seed{s}/best_test.pt')==meta['teachers'][str(s)]
    path=src/'T1_A1'/(ds+'.pt')
    assert kd.digest(path)==meta['cache'] and kd.digest(src/'train_T3.pt')==meta['replay']
    data=torch.load(path,map_location='cpu',weights_only=False)
    assert list(data)==cfg['train_dialogue_ids'] and not set(data).intersection(cfg['test_dialogue_ids'])
    probs,labels=zip(*data.values())
    p,y=torch.cat(probs),torch.cat(labels)
    raw=torch.load(src/'train_T3.pt',map_location='cpu',weights_only=True)
    votes,truth=(raw['p'],raw['y']) if ds=='meld' else (raw[0],raw[2])
    assert torch.equal(y,truth)
    torch.testing.assert_close(votes.mean(1),p)
    idx=torch.arange(len(y))
    py=p[idx,y]
    wrong=p.max(1).values>py
    any_right=(votes.argmax(2)==y[:,None]).any(1)
    pooled=project(p,y)
    t=pooled[idx,y]
    assert (t>=pooled.max(1).values).all() and torch.equal(pooled[~wrong],p[~wrong])
    matched=p.clone()
    matched[wrong]*=((1-t[wrong])/(1-py[wrong]))[:,None]
    matched[idx,y]=t
    assert torch.equal(matched[idx,y],t)
    keep=wrong&any_right
    modes=dict(pool=pooled,mass=matched,partial=torch.where(keep[:,None],pooled,p))
    for mode,q in modes.items():
        mask=keep if mode=='partial' else wrong
        torch.testing.assert_close(q.sum(1),torch.ones(len(y)))
        assert q.min()>=0 and torch.equal(q[~mask],p[~mask])
        torch.testing.assert_close((q-p).abs().sum(1)/2,q[idx,y]-py)
        dest=Path('../'+ds+'_'+mode)
        output=dest/(ds+'.pt')
        torch.save(dict(zip(data,zip(q.split(list(map(len,labels))),labels))),output)
        info=dict(meta,method=mode,source_cache=meta['cache'],cache=kd.digest(output),n=len(y),
                  changed=int(mask.sum()),multi=int(((p>t[:,None]).sum(1)>1)[mask].sum()),
                  orig=float(py[mask].mean()),adjusted=float(q[idx,y][mask].mean()),
                  tv=float((q-p).abs().sum(1).mean()/2),still_below=int((q.max(1).values>q[idx,y]).sum()))
        (dest/(ds+'.json')).write_text(json.dumps(info,indent=2))
        print(ds,mode,info['changed'],info['multi'],info['tv'],flush=True)


if __name__=='__main__':
    ds,mode,seed,action=sys.argv[1:]
    kd.ALPHA=1.
    torch.set_num_threads(1)
    if action=='prepare':
        torch.testing.assert_close(project(torch.tensor([[.1,.6,.3],[.1,.45,.45],[.6,.1,.3]]),
                                           torch.zeros(3,dtype=torch.long)),
                                   torch.tensor([[.35,.35,.3],[1/3]*3,[.6,.1,.3]]))
        prepare(ds)
    else:
        assert kd.read(Path(ds+'.json'))['method']==mode
        kd.run(action,ds,int(seed))
