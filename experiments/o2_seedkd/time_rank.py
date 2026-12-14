"""Separate the source of target-class probabilities from their within-class ranking."""
import json
import sys
from pathlib import Path
import torch
from scipy.stats import spearmanr,rankdata
from .attenuate import base,control,report
from .folds import ids,stages,kd


def prepare():
    y=None
    soft={}
    conf={}
    for e in stages:
        bank=torch.load(base/f'logits{e}.pt',weights_only=True)
        cache=torch.load(base/f'kd{e}.pt',weights_only=True)
        assert list(bank)==list(cache)==ids
        z,labels=zip(*bank.values())
        if y is None:
            y=torch.cat(labels)
            lengths=list(map(len,labels))
            idx=torch.arange(len(y))
        assert torch.equal(y,torch.cat(labels))
        p=torch.cat(z,1).double().softmax(-1).mean(0)
        conf[e]=p[idx,y]
        soft[e]=torch.cat([v for v,_ in cache.values()])
        torch.testing.assert_close(p.float(),soft[e])
    assert len(y)==5810
    early=soft[20]
    late=soft[100]
    rank=early.clone()
    ranks={}
    for e in stages:
        ranks[e]=torch.zeros(len(y),dtype=torch.double)
        for c in y.unique():
            ix=idx[y==c]
            order=ix[conf[e][ix].argsort(stable=True)]
            ranks[e][ix]=torch.tensor(rankdata(conf[e][ix]))/len(ix)
            if e==100:
                rank[order]=early[ix[early[ix,c].argsort(stable=True)]]
                assert torch.equal(rank[order,c],early[ix,c].sort().values)
    for name,q in [('direct20',early),('rank20',rank)]:
        v=control(late,q,y)
        torch.save(dict(zip(ids,zip(v.split(lengths),labels))),name+'.pt')
        soft[name]=v
    # Only after both new banks are frozen, read the old control for comparison.
    old=torch.load('../O2_KDMassControls_20261214/difficulty.pt',weights_only=True)
    assert list(old)==ids and torch.equal(y,torch.cat([v for _,v in old.values()]))
    soft['difficulty']=torch.cat([v for v,_ in old.values()])
    def compare(p,q):
        m=(p+q)/2
        js=torch.special.entr(m)-(torch.special.entr(p)+torch.special.entr(q))/2
        return dict(js=float(js.sum(1).mean()),tv=float((p-q).abs().sum(1).mean()/2),
                    true_mae=float((p[idx,y]-q[idx,y]).abs().mean()),
                    top1_agreement=float((p.argmax(1)==q.argmax(1)).double().mean()),
                    true_mean=float(q[idx,y].mean()),rho=float(spearmanr(p[idx,y],q[idx,y]).statistic))
    audit=dict(versus20={k:compare(early,q) for k,q in soft.items()},
               versusDifficulty=compare(soft['difficulty'],soft['rank20']),
               ranking={},trajectories={})
    for e in stages:
        audit['ranking'][e]=dict(rho=float(spearmanr(conf[20],conf[e]).statistic),
            class_relative_rho=float(spearmanr(ranks[20],ranks[e]).statistic),
            hardest_fifth_overlap=float((ranks[e][ranks[20]<=.2]<=.2).double().mean()),
            saturation=float((soft[e][idx,y]==1).double().mean()))
    for j in range(5):
        mask=(ranks[20]>j/5)&(ranks[20]<=(j+1)/5)
        audit['trajectories'][j]=dict(n=int(mask.sum()),true=[float(conf[e][mask].mean()) for e in stages])
    Path('audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare()
    else:
        report(('direct20','rank20'))
