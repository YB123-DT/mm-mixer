"""Factor human-target supervision into mass, alternatives, and example-level alignment."""
import sys
from pathlib import Path
import torch
from torch.nn.functional import one_hot
from targets import construct,shuffled

MODES=('human','amount','identity','permute','pair','smooth','bounded','overlap')


def decompose(b,mode):
    if mode not in MODES:
        return construct(b,mode)
    q,y,h,valid = b['p'].mean(1),b['y'],b['h'],b['valid']
    c=q.size(1)
    gt=one_hot(y,c).bool()
    human=h/h.sum(1,keepdim=True).clamp_min(1e-12)
    use=valid & (h.sum(1)>0)
    mix=.5*(human+q)
    def remainder(target):
        return target.masked_fill(gt,0)
    def cond(target):
        a=remainder(target)
        return a/a.sum(1,keepdim=True).clamp_min(1e-25)
    r=remainder(q).sum(1,keepdim=True)
    u=cond(q)
    v=cond(human)
    index=torch.arange(len(y))
    j=u.argmax(1)
    if mode=='human':
        t=human
    elif mode=='amount':
        t=mix*gt+u*remainder(mix).sum(1,keepdim=True)
    elif mode=='identity':
        t=q*gt+cond(mix)*r
    elif mode=='permute':
        t=.5*(q+shuffled(human,q,y,use))
    elif mode=='pair':
        # Human probabilities define ambiguity between y and the teacher rival.
        # Keep all remaining probabilities and adjust the pair's conditional odds.
        hm=human[index,y]+human[index,j]
        a=human[index,j]/hm.clamp_min(1e-20)
        change=.5*(a*(q[index,y]+q[index,j])-q[index,j])*(hm>0)
        t=q.clone()
        t[index,j]+=change
        t[index,y]-=change
    elif mode=='smooth':
        # Train-only constant mass, same class-average competitor budget as the blend.
        t=q.clone()
        for k in y.unique():
            rows=use&(y==k)
            mass=remainder(mix)[rows].sum(1).mean()
            t[rows]=(1-mass)*gt[rows]+mass*u[rows]
    elif mode=='bounded':
        # Project mixture ambiguity onto the student's teacher-derived set of competitors.
        # Largest allowed non-target mass that keeps y on top.
        cap=1/(1+u.amax(1,keepdim=True))
        size=torch.minimum(remainder(mix).sum(1,keepdim=True),cap)
        t=(1-size)*gt+size*u
    elif mode=='overlap':
        # Split total ambiguity between the two sources according to their Hellinger affinity.
        affinity=(u*v).sqrt().sum(1,keepdim=True).clamp(0,1)
        mass=remainder(mix).sum(1,keepdim=True)
        t=(1-mass)*gt+mass*(affinity*cond(mix)+(1-affinity)*u)
    t=torch.where(use[:,None],t,q)
    assert t.min()>=0 and torch.isfinite(t).all() and torch.equal(t[~use],q[~use])
    torch.testing.assert_close(t.sum(1),torch.ones(len(t)),atol=1e-6,rtol=0)
    if mode in ('amount','overlap'):
        torch.testing.assert_close(t[gt&use[:,None]],mix[gt&use[:,None]])
    if mode=='identity':
        assert torch.equal(t[gt],q[gt])
    if mode=='bounded':
        assert (t[use].amax(1)-t[index,y][use]).max()<1e-6
    if mode=='smooth':
        for k in y.unique():
            take=use&(y==k)
            torch.testing.assert_close(t[take,k].mean(),mix[take,k].mean())
    return t,dict(method=mode,n=len(y),valid=int(use.sum()),tv=float(.5*(t-q).abs().sum(1).mean()),
                  top_changed=int((q.argmax(1)!=t.argmax(1)).sum()),rival_changed=int((j!=cond(t).argmax(1)).sum()),
                  mean_py=float(t[gt].mean()),errors=int((t.argmax(1)!=y).sum()))


if __name__=='__main__':
    from cv import run
    run(Path(sys.argv[1]),sys.argv[3:] or MODES,tuple(map(int,sys.argv[2].split(','))),decompose)
