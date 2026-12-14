"""Read archived train-only teacher probabilities. Emit only aggregate statistics."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import torch


def entropy(p):
    return -torch.special.xlogy(p,p).sum(-1)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(ds):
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
    assert torch.equal(y,y_ref) and p.shape==(len(y),3,len(cfg['classes']))
    torch.testing.assert_close(p.mean(1),q_ref)
    assert p.min()>=0 and torch.isfinite(p).all()
    torch.testing.assert_close(p.sum(-1),torch.ones_like(p[:,:,0]))
    p=p.double()/p.double().sum(-1,keepdim=True)
    q=p.mean(1)
    h=entropy(q)
    within=entropy(p).mean(1)
    js=h-within
    torch.testing.assert_close(js,(torch.special.xlogy(p,p)-torch.special.xlogy(p,q[:,None])).sum(-1).mean(1))
    other=p.masked_fill(torch.nn.functional.one_hot(y,q.size(-1))[:,None].bool(),0)
    mass=other.sum(-1)
    binary=torch.stack((1-mass,mass),-1).clamp_min(0)
    js_y=entropy(binary.mean(1))-entropy(binary).mean(1)
    cond=other/mass[:,:,None].clamp_min(1e-300)
    mixture=other.mean(1)/mass.mean(1)[:,None].clamp_min(1e-300)
    nt_h=mass.mean(1)*entropy(mixture)
    nt_within=(mass*entropy(cond)).mean(1)
    js_other=nt_h-nt_within
    torch.testing.assert_close(js,js_y+js_other,atol=1e-10,rtol=0)
    assert min(js.min(),js_y.min(),js_other.min())>=-1e-10
    top=p.argmax(-1)
    agree=(top==top[:,:1]).all(1)
    runner=q.topk(2,dim=1).indices[:,1]
    runner_mass=p.gather(2,runner[:,None,None].expand(-1,3,1)).squeeze(-1)
    supported=top==runner[:,None]
    for group,m in [('all',torch.ones_like(agree)),('agree',agree),('disagree',~agree)]:
        def avg(x):
            return x[m].double().mean().item()
        def share(x,total):
            return 100*avg(x)/avg(total)
        yield dict(ds=ds,group=group,n=int(m.sum()),entropy=avg(h),within=avg(within),js=avg(js),
                   js_pct=share(js,h),js_true_rest=avg(js_y),js_other=avg(js_other),
                   js_other_pct_of_js=share(js_other,js),other_entropy=avg(nt_h),
                   other_within=avg(nt_within),js_pct_of_other_entropy=share(js_other,nt_h),
                   other_mass=avg(mass),runner_prob=avg(runner_mass),
                   runner_top1_n=int((supported.any(1)&m).sum()),
                   runner_mass_from_top1_pct=share(runner_mass*supported,runner_mass),
                   js_larger_n=int(((js>within)&m).sum()))


if __name__=='__main__':
    rows=[r for ds in ('iemocap','meld') for r in audit(ds)]
    out=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
