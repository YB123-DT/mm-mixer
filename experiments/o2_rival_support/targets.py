"""Training-only candidate emotion targets. Input h contains vote fractions, including multi-select."""
import torch
from torch.nn.functional import one_hot

HUMAN = ('mean','votes','veto','lift','balance','shuffled')


def balance(base,score,group):
    # KL projection onto original row sums and class-pair totals, with structural zeros fixed.
    q=base.double()
    out=q.clone()
    for c in group.unique():
        ix=group==c
        u=q[ix]
        rows=u.sum(1,keepdim=True)
        cols=u.sum(0,keepdim=True)
        x=u*score[ix].double().exp()
        for _ in range(500):
            x*=rows/x.sum(1,keepdim=True).clamp_min(1e-30)
            x*=cols/x.sum(0,keepdim=True).clamp_min(1e-30)
            if (x.sum(1,keepdim=True)-rows).abs().max()<1e-9:
                break
        torch.testing.assert_close(x.sum(1,keepdim=True),rows,rtol=0,atol=1e-7)
        torch.testing.assert_close(x.sum(0,keepdim=True),cols,rtol=0,atol=1e-7)
        out[ix]=x
    return out.float()


def shuffled(h,q,y,valid):
    ids=torch.arange(len(y))
    # Preserve the entire vote vector within each (class, true-probability bin).
    strata=y*21+(q[ids,y]*20).long()
    gen=torch.Generator().manual_seed(20261215)
    order=ids.clone()
    for k in strata[valid].unique():
        rows=ids[valid & (strata==k)]
        order[rows]=rows[torch.randperm(len(rows),generator=gen)]
    assert torch.equal(strata[order],strata) and torch.equal(order.sort().values,ids)
    return h[order]


def construct(b,mode):
    q,y,h,valid=b['p'].mean(1),b['y'],b['h'],b['valid']
    n,c=q.shape
    gt=one_hot(y,c).bool()
    i=torch.arange(n)
    alt=q.masked_fill(gt,0)
    j=alt.argmax(1)
    if mode=='mean':
        t=q.clone()
    elif mode=='votes':
        # Direct 50:50 distribution blend; renormalize in-vocabulary votes.
        votes=h/h.sum(1,keepdim=True).clamp_min(1e-12)
        t=torch.where((h.sum(1)>0)[:,None],.5*(q+votes),q)
    elif mode=='veto':
        # Correct only wrong rivals lacking any human support. Retain all other classes.
        delta=(q[i,j]-q[i,y]).clamp_min(0)*.5*(h[i,j]==0)
        t=q.clone()
        t[i,j]-=delta
        t[i,y]+=delta
    elif mode in ('lift','balance','shuffled'):
        if mode=='shuffled':
            h=shuffled(h,q,y,valid)
        # A 1/3 vote corresponds to a factor two before normalization.
        score=h*float(3*torch.log(torch.tensor(2.)))
        if mode=='lift':
            # Remove the typical level of support given the annotated class.
            for k in y.unique():
                rows=(y==k)&valid
                score[rows]-=score[rows].mean(0)
            t=(q*score.exp())
            t/=t.sum(1,keepdim=True)
        else:
            t=q.clone()
            t[valid]=balance(alt[valid],score[valid],y[valid])+q[valid]*gt[valid]
            assert torch.equal(t[gt],q[gt])
    else:
        raise ValueError(mode)
    t[~valid]=q[~valid]
    assert torch.isfinite(t).all() and t.min()>=0 and torch.equal(t[~valid],q[~valid])
    torch.testing.assert_close(t.sum(1),torch.ones(n),atol=1e-6,rtol=0)
    new=t.masked_fill(gt,0).argmax(1)
    return t,dict(method=mode,n=n,valid=int(valid.sum()),tv=float(.5*(t-q).abs().sum(1).mean()),
                  top_changed=int((q.argmax(1)!=t.argmax(1)).sum()),rival_changed=int((j!=new).sum()),
                  mean_py=float(t[gt].mean()),errors=int((t.argmax(1)!=y).sum()))
