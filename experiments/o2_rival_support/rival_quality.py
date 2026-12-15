"""Validate whether teachers predict which other emotions raters endorsed."""
from pathlib import Path
import csv
import torch
from torch.nn.functional import one_hot
from heldout import heldout
from human import m3_annotations
from panel_cache import m3, M3, FULL, read, SEEDS
from panel import held_class


def conditional(y, probs):
    gt = one_hot(y,probs.shape[-1]).bool()
    a = probs.masked_fill(gt,0)
    return a / a.sum(-1,keepdim=True).clamp_min(1e-25)


def rates(b):
    y = b['y']
    obs = conditional(y, b['h'])
    model = conditional(y, b['p'].mean(1))
    keep = b['valid'] & (obs.sum(1)>0)
    return obs, model, keep


def reference(train,y):
    obs, _, keep = rates(train)
    m = torch.stack([obs[keep & (train['y']==c)].mean(0) for c in range(obs.size(1))])
    assert torch.isfinite(m).all()
    return m[y]


@torch.no_grad()
def development(ds,b):
    if ds=='iemocap':
        probs, session = heldout(b)
        ref = torch.zeros_like(b['h'])
        for f in range(1,5):
            train = torch.load(f'cv{f}.bundle', weights_only=False)
            assert set(train['keys']) == {key for key in b['keys'] if int(key[4])!=f}
            ref[session==f] = reference(train, b['y'][session==f])
        return dict(b, p=probs), ref
    cfg = read(FULL/'f4_human_0/config.json')
    rows = m3.load(M3,M3/cfg['pickle'])['val']
    ann = m3_annotations(M3,'val')
    assert set(rows)==set(ann) and not set(rows).intersection(b['keys'])
    counts = torch.tensor([row for k in rows for row in ann[k]])
    y = torch.cat([r[-1] for r in rows.values()])
    assert len(y)==2821 and torch.equal(y,counts[:,0])
    h = counts[:,2:]/counts[:,1:2]
    models = []
    for s in SEEDS:
        root = Path(f'../O2_M3ED_20261213/f4/ce_{s}')
        model = m3.O2('m3ed')
        model.load_state_dict(torch.load(root/'best.pt', map_location='cpu', weights_only=True))
        model.eval().cuda()
        record = read(root/'metrics.json')
        assert record['selection']=='val_wf1' and record['seed']==s
        assert m3.score(model,rows,'cuda')==record['val'][record['epoch']-1]
        models.append(model)
    bank = m3.cache(models,rows,'cuda')
    assert list(bank)==list(rows)
    p = torch.cat(list(bank.values()),1).transpose(0,1)
    return dict(p=p,y=y,h=h,valid=torch.ones_like(y,dtype=torch.bool),names=b['names']),reference(b,y)


def compare(ds,split,b,ref):
    obs, t, keep = rates(b)
    y = b['y']
    torch.testing.assert_close(ref[keep].sum(-1),torch.ones_like(y[keep]).float())
    for name, use in [('all',keep)]+[(c,keep&(y==k)) for k,c in enumerate(b['names'])]:
        a = obs[use].double()
        def score(x):
            v = x[use].double()
            brier = ((v-a)**2).sum(1).mean()
            share = a.gather(1,v.argmax(1,keepdim=True)).mean()
            return float(brier),float(share)
        tb, ts = score(t)
        rb, rs = score(ref)
        yield [ds,split,name,int(use.sum()),tb,rb,rb-tb,ts,rs]


if __name__=='__main__':
    with open('rival_quality.csv','w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('dataset split label n teacher_sq_error ref_sq_error advantage teacher_share ref_share'.split())
        for ds in ('iemocap','f4'):
            b = torch.load(ds+'.bundle',weights_only=False)
            e, _, keep = rates(b)
            r = held_class(e,b['y'],b['lengths'],keep)
            w.writerows(compare(ds,'train',b,r))
            b,r = development(ds,b)
            w.writerows(compare(ds,'dev',b,r))
