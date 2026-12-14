"""Exact within-label permutation expectations for three frozen O2 teachers."""
import csv
import json
from pathlib import Path
import sys
import torch
from entropy_sources import digest


def analyze(ds):
    root=Path(ds)
    meta=json.loads((root/'T1_A1'/f'{ds}.json').read_text())
    source=root/'train_T3.pt'
    bank=root/'T1_A1'/f'{ds}.pt'
    assert digest(source)==meta['replay'] and digest(bank)==meta['cache']
    assert meta['alpha']==meta['temperature']==1 and len(meta['teachers'])==3
    raw=torch.load(source,map_location='cpu',weights_only=True)
    p,y=(raw['p'],raw['y']) if ds=='meld' else (raw[0],raw[2])
    saved=torch.load(bank,map_location='cpu',weights_only=False)
    cfg=json.loads((root/'base'/f'{ds}_O2_seed0/config.json').read_text())
    assert list(saved)==cfg['train_dialogue_ids'] and not set(saved).intersection(cfg['test_dialogue_ids'])
    q_ref,y_ref=map(torch.cat,zip(*saved.values()))
    names=cfg['classes']
    c=len(names)
    assert torch.equal(y,y_ref) and p.shape==(len(y),3,c)
    torch.testing.assert_close(p.mean(1),q_ref)
    assert p.min()>=0 and torch.isfinite(p).all()
    torch.testing.assert_close(p.sum(-1),torch.ones_like(p[:,:,0]))
    p=p.double()/p.double().sum(-1,keepdim=True)
    true=torch.nn.functional.one_hot(y,c).bool()
    py=p[true[:,None].expand_as(p)].view(-1,3)
    span=py.max(1).values-py.min(1).values
    other=p.masked_fill(true[:,None],0)
    best=other.topk(2).values
    assert (best[:,:,0]>best[:,:,1]).all()
    alt=other.argmax(-1)
    common=(alt==alt[:,:1]).all(1)
    top=p.argmax(-1)
    split=(top!=top[:,:1]).any(1)
    mass=other.mean(1).sum(1)
    tv=(other.mean(1)-mass[:,None]/(c-1)).masked_fill(true,0).abs().sum(1)/2
    def row(group,mask):
        expected=0.
        for k in range(c):
            t=alt[mask&(y==k)]
            if len(t):
                freq=torch.nn.functional.one_hot(t,c).double().mean(0)
                expected+=len(t)*float(freq.prod(0).sum())
        m=mask&common
        count=int(mask.sum())
        def pct(x):
            return 100*float(x[mask].double().mean())
        return dict(dataset=ds,group=group,n=count,common=int(m.sum()),common_pct=pct(common),
                    shuffled_pct=100*expected/count,mean_true_span=pct(span),other_mass_pct=pct(mass),
                    common_mass_share=100*float(mass[m].sum()/mass[mask].sum()),
                    common_tv_share=100*float(tv[m].sum()/tv[mask].sum()),
                    shared_candidate_share=100*float(other[m].mean(1).max(1).values.sum()/mass[m].sum()) if m.any() else '')
    for group,mask in [('all',y>=0),('span_lt_10',span<.1),('span_10_30',(span>=.1)&(span<.3)),
                       ('span_ge_30',span>=.3),('top_disagree',split),('top_agree',~split),
                       ('all_correct',(top==y[:,None]).all(1)),('all_wrong',(top!=y[:,None]).all(1))]:
        yield row(group,mask)
    for k,name in enumerate(names):
        mask=y==k
        r=row('label_'+name,mask)
        counts=alt[mask&common,0].bincount(minlength=c)
        yield dict(r,most_common=names[int(counts.argmax())],most_common_n=int(counts.max()))


if __name__=='__main__':
    rows=[r for ds in ('iemocap','meld') for r in analyze(ds)]
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[-1]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
