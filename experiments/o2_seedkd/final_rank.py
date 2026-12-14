"""Fixed, train-only target reshaping from the epoch-100 teacher ensemble."""
import json
import sys
from pathlib import Path
import torch
from .attenuate import base, control, report
from .folds import ids, kd

groups=('finalRank','flat90','permRank')


def prepare():
    file=base/'logits100.pt'
    bank=torch.load(file,weights_only=True,map_location='cpu')
    assert list(bank)==ids
    z,ys=zip(*bank.values())
    lengths=list(map(len,ys))
    z,y=torch.cat(z,1).double(),torch.cat(ys)
    assert z.shape==(3,5810,6)
    p=z.softmax(-1).mean(0)
    idx=torch.arange(len(y))
    # Rank by log error probability to avoid cancellation at confidence near one.
    logs=z.log_softmax(-1).masked_fill(torch.nn.functional.one_hot(y,6).bool(),-torch.inf)
    difficulty=logs.logsumexp(-1).logsumexp(0)
    rank=torch.empty_like(difficulty)
    perm=torch.empty_like(y)
    gen=torch.Generator().manual_seed(2025)
    for c in y.unique():
        ix=idx[y==c]
        order=ix[difficulty[ix].argsort(descending=True,stable=True)]
        rank[order]=(torch.arange(len(ix),dtype=torch.double)+.5)/len(ix)
        perm[ix]=ix[torch.randperm(len(ix),generator=gen)]
    mass=1-.5*(1-rank)**4
    assert torch.equal(y,y[perm])
    audit=dict(logits_sha256=kd.digest(file))
    for mode,v in zip(groups,(mass,torch.full_like(mass,.9),mass[perm])):
        # Supply a normalized distribution to the shared control function.
        q=control(p.float(),torch.nn.functional.one_hot(y,6).float()*v.float()[:,None]
                  +(1-torch.nn.functional.one_hot(y,6).float())*((1-v.float())/5)[:,None],y)
        assert torch.equal(q[idx,y],v.float())
        assert (q.argmax(-1)==y).all()
        for c in y.unique():
            assert abs(float(v[y==c].mean())-.9)<1e-5
        torch.save(dict(zip(ids,zip(q.split(lengths),ys))),mode+'.pt')
        audit[mode]=dict(true=float(v.mean()),entropy=float(torch.special.entr(q).sum(1).mean()),
                         min=float(v.min()),max=float(v.max()))
    Path('audit.json').write_text(json.dumps(audit,indent=2)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        prepare()
    else:
        report(groups)
