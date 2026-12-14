"""Train one O2 per target and seed. Run from dataset_mode_seed/."""
import json
from pathlib import Path
import sys
import torch
import kd


def construct(p,y,mode,seed):
    n,c=p.shape
    idx=torch.arange(n)
    py=p[idx,y]
    alt=p.clone()
    alt[idx,y]=-1
    best=alt.topk(2).values
    assert (best[:,0]>best[:,1]).all()
    j=alt.argmax(1)
    selected=j
    q=torch.zeros_like(p)
    if mode=='K3':
        tail=(1-py-p[idx,j])
        assert tail.min()>=-1e-6
        q[:]=tail.clamp_min(0)[:,None]/(c-2)
        q[idx,j]=p[idx,j]
        assert torch.equal(q[idx,j],p[idx,j])
        mask=torch.ones_like(q,dtype=torch.bool)
        mask[idx,j]=mask[idx,y]=False
        rest=q[mask].view(n,c-2)
        assert torch.equal(rest,rest[:,:1].expand_as(rest))
    else:
        assert mode in ('K4','K5')
        if mode=='K5':
            draw=torch.randint(c-1,(n,),generator=torch.Generator().manual_seed(20261214+seed))
            selected=draw+(draw>=y).long()
        q[idx,selected]=1-py
    q[idx,y]=py
    assert (selected!=y).all() and torch.equal(q[idx,y],py) and q.min()>=0
    torch.testing.assert_close(q.sum(1),torch.ones(n))
    if mode=='K5':
        control,_=construct(p,y,'K4',seed)
        assert torch.equal(q.sort(1).values,control.sort(1).values)
    return q,int((selected==j).sum())


def prepare(ds,mode,seed):
    cfg=kd.setup(ds,seed)
    src=Path('../../O2_KDHigh_20261213')/ds/'T1_A1'
    meta=kd.read(src/(ds+'.json'))
    assert meta['temperature']==meta['alpha']==1 and kd.digest(src/(ds+'.pt'))==meta['cache']
    for s in kd.SEEDS:
        assert kd.digest(Path('base')/f'{ds}_O2_seed{s}/best_test.pt')==meta['teachers'][str(s)]
    data=torch.load(src/(ds+'.pt'),map_location='cpu',weights_only=False)
    assert list(data)==cfg['train_dialogue_ids'] and not set(data).intersection(cfg['test_dialogue_ids'])
    probs,labels=zip(*data.values())
    p,y=torch.cat(probs),torch.cat(labels)
    assert p.size(1)==len(cfg['classes'])
    torch.testing.assert_close(p.sum(1),torch.ones(len(p)))
    q,hits=construct(p,y,mode,seed)
    torch.save(dict(zip(data,zip(q.split(list(map(len,labels))),labels))),ds+'.pt')
    meta.update(method=mode,source_cache=meta['cache'],cache=kd.digest(ds+'.pt'),n=len(y),
                match_top_other=hits,draw_seed=20261214+seed if mode=='K5' else None,
                tv=float((q-p).abs().sum(1).mean()/2))
    Path(ds+'.json').write_text(json.dumps(meta,indent=2))
    kd.run('check',ds,seed)


if __name__=='__main__':
    ds,mode,s,action=sys.argv[1:]
    seed=int(s)
    assert seed in kd.SEEDS
    kd.ALPHA=1.
    torch.set_num_threads(1)
    if action=='prepare':
        prepare(ds,mode,seed)
    else:
        assert action in ('train','verify') and kd.read(Path(ds+'.json'))['method']==mode
        kd.run(action,ds,seed)
