"""Direct formula, analytic gradients, row-swap counterexample and class-only null."""
import torch
from allocation import terms
torch.set_num_threads(1)
torch.manual_seed(43)
q=torch.tensor([[.6,.3,.1],[.6,.1,.3]],dtype=torch.double)
t=terms(q.flip(0).log(),q,torch.tensor([0,0]))
torch.testing.assert_close(t,torch.tensor([0.,0.,.2*torch.log(torch.tensor(3.)).item()],dtype=torch.double))
for n in (4,100,1000):
    y=torch.randint(0,6,(n,))
    q=torch.randn(n,6,dtype=torch.double).softmax(1)
    z=torch.randn_like(q,requires_grad=True)
    mask=torch.nn.functional.one_hot(y,6).bool()
    a=q.masked_fill(mask,0)
    v=z.masked_fill(mask,-torch.inf).softmax(1)
    b=v*a.sum(1,keepdim=True)
    def group(x):return torch.zeros(6,6,dtype=x.dtype).index_add(0,y,x)[y]
    d=b*group(a)/group(b).clamp_min(1e-100)-a
    r=terms(z,q,y)
    grad=torch.autograd.grad(r[-1],z)[0]
    torch.testing.assert_close(grad,(d-v*d.sum(1,keepdim=True))/n,atol=1e-12,rtol=1e-12)
    assert torch.isfinite(grad).all()
print('row-swap and analytic derivatives passed')
