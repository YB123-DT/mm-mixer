"""KL chain rule on (turn, competitor), conditional on the annotated class."""
import torch
from torch.nn import functional as F

def terms(z,q,y):
    # Use teacher residual mass for both joint distributions.
    z=z.double()
    q=q.double()
    exclude=F.one_hot(y,q.shape[1]).bool()
    a=q.masked_fill(exclude,0)
    logv=z.masked_fill(exclude,-torch.inf).log_softmax(-1).masked_fill(exclude,0)
    m=a.sum(1,keepdim=True)
    b=m*logv.exp().masked_fill(exclude,0)
    def log(t):return t.clamp_min(1e-100).log()
    def group(t):return torch.zeros((q.size(1),q.size(1)),device=q.device,dtype=t.dtype).index_add(0,y,t)
    A,B=group(a),group(b)
    marginal=(A*(log(A)-log(B))).sum()/len(y)
    alloc=(a*(log(a)-log(m)-logv-(log(A)-log(B))[y])).sum()/len(y)
    true=q.masked_select(exclude)
    lp=z.log_softmax(1)
    other=z.masked_fill(exclude,-torch.inf).logsumexp(1)-z.logsumexp(1)
    binary=(true*(log(true)-lp.masked_select(exclude))+m[:,0]*(log(m[:,0])-other)).mean()
    return torch.stack([binary,marginal,alloc])

if __name__=='__main__':
    torch.manual_seed(42)
    for n,c in [(1,6),(500,7),(30,6)]:
        z=torch.randn(n,c,dtype=torch.double,requires_grad=True)
        y=torch.randint(c,(n,))
        q=torch.randn(n,c,dtype=torch.double).softmax(1)
        t=terms(z,q,y)
        ref=F.kl_div(z.log_softmax(1),q,reduction='batchmean')
        torch.testing.assert_close(t.sum(),ref,atol=1e-11,rtol=1e-11)
        assert t.min()>-1e-12
        grad=lambda f:torch.autograd.grad(f,z,retain_graph=True)[0]
        torch.testing.assert_close(grad(t.sum()),grad(ref),atol=1e-11,rtol=1e-11)
        torch.testing.assert_close(grad(t[2]).gather(1,y[:,None]),torch.zeros(n,1,dtype=z.dtype))
        if n>1: assert grad(t[2]).norm()>1e-7
        if n==1: assert abs(t[2])<1e-12
    print('value, gradients, nonnegativity, singleton, nonzero change, zero true-logit gradient passed')
