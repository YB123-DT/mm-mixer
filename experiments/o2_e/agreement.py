"""Compare same-item rival agreement with independent draws within the true class."""
import csv
import hashlib
import json
from pathlib import Path

import torch
from experiments.o2_m3ed.run import load, LABELS


def read(path):
    return json.loads(Path(path).read_text())


def inputs():
    orig = Path('../O2_KDHigh_20261213/iemocap')
    src = orig/'T1_A1/iemocap.pt'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==read(src.with_suffix('.json'))['cache']
    bank = torch.load('../O2_E_20261214/iemocap/iemocap.bank',weights_only=False)
    cache = torch.load(src,weights_only=False)
    assert list(bank)==list(cache)
    p = torch.cat([r[0] for r in bank.values()]).transpose(1,2)
    torch.testing.assert_close(p.mean(1),torch.cat([r[0] for r in cache.values()]),atol=1e-6,rtol=0)
    names = read(orig/'base/iemocap_O2_seed0/config.json')['classes']
    yield 'iemocap',p,torch.cat([r[1] for r in cache.values()]),names
    cfg = read('../O2_M3E_20261214/f4_E4_0/config.json')
    root = Path('/data2/yb/datasets/M3ED/official')
    rows = load(root,root/cfg['pickle'])['train']
    bank = torch.load('../O2_M3E_20261214/f4.pt',weights_only=True)
    assert list(bank)==list(rows)
    p = torch.cat(list(bank.values()),1)
    assert hashlib.sha256(p.numpy().tobytes()).hexdigest()==cfg['target_sha256']
    yield 'f4',p.transpose(0,1),torch.cat([row[-1] for row in rows.values()]),LABELS


def describe(ds,p,y,names,out):
    n,_,c = p.shape
    torch.testing.assert_close(p.sum(-1),torch.ones(n,3))
    x = p.double().masked_fill(torch.nn.functional.one_hot(y,c)[:,None].bool(),0)
    assert (x.topk(2).values.diff(dim=-1)<0).all()
    vote = torch.nn.functional.one_hot(x.argmax(-1),c).double()
    counts = vote.sum(1)
    agree = counts.max(1).values
    avg = x.mean(1)
    total = avg.sum(1)
    ranked = avg.argsort(1,descending=True)
    top = ranked[:,0]
    mass = avg.gather(1,ranked).cumsum(1)/total[:,None]
    equal = (x/x.sum(-1,keepdim=True)).mean(1).argmax(1)
    def row(label,index):
        v = vote[index].mean(0)
        null = float(v.prod(0).sum())
        def pct(t):
            return round(100*t[index].double().mean().item(),3)
        a = agree[index]
        hit = counts[index].gather(1,top[index,None]).flatten()
        majority = a==2
        flip = top[index]!=equal[index]
        return [ds,label,int(index.sum()),pct(agree==3),round(100*null,3),pct(agree==2),
                pct(agree==1),pct(total),pct(mass[:,0]),pct(mass[:,1]),pct(mass[:,2]),
                int(majority.sum()),int((majority & (hit!=2)).sum()),int(flip.sum()),
                int((majority & flip & (hit!=2) & (counts[index].gather(1,equal[index,None]).flatten()==2)).sum()),
                names[int(top[index].bincount().argmax())]]
    rows = [row(label,y==i) for i,label in enumerate(names)]
    allrow = row('all',y>=0)
    allrow[4] = round(sum(r[2]*r[4] for r in rows)/n,3)
    out.writerows([allrow,*rows])
    print(allrow)
    for k in (3,2,1):
        r = row('support'+str(k),agree==k)
        r[4] = ''
        out.writerow(r)
        print(r)


if __name__ == '__main__':
    with open('agreement.csv','w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('dataset label n unanimous_pct class_null_pct two_pct distinct_pct residual_pct top1_pct top2_pct top3_pct two_n majority_missed equal_changes majority_restored common_rival'.split())
        for args in inputs():
            describe(*args,writer)
