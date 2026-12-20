"""Discriminate an observed transition from persistence and reversal."""
from pairing import edges,permute
import torch
import torch.nn.functional as F

def contrast(x,h,arm):
    if arm==3:
        return F.softplus(-x)
    return torch.logsumexp(torch.stack([torch.zeros_like(x),-x,-x-h]),0)

def objective(z,y,arm,b):
    ce=sum(F.cross_entropy(v,y) for v in z)
    i,j=edges(b)
    if not len(i):return ce
    if arm==2:j=permute(y,i,j)
    a,c=y[i],y[j]
    x=z[:,i,a]-z[:,i,c]
    h=z[:,j,c]-z[:,j,a]
    return ce+.1*contrast(x,h,arm).mean(1).sum()

if __name__=='__main__':
    x=torch.tensor([-2.,1.],requires_grad=True)
    h=torch.tensor([10.,-1.],requires_grad=True)
    loss=contrast(x,h,1)
    assert loss[0]>2 and F.softplus(-x-h)[0]<.001
    loss.sum().backward()
    assert x.grad[0]<-.88 and (h.grad.abs()<=x.grad.abs()).all()
    y=torch.tensor([0,1,2,1,0,2])
    b=dict(qmask=F.one_hot(torch.tensor([[0,1,0,1],[0,0,0,0]])),umask=torch.tensor([[1,1,1,1],[1,1,0,0]]).bool(),labels=torch.tensor([[0,1,2,1],[0,2,-1,-1]]))
    for arm in [1,2,3]:
        z=torch.randn(1,6,3,requires_grad=True)
        v=objective(z,y,arm,b)
        v.backward()
        assert objective(z-.01*z.grad,y,arm,b)<v
    print('passed')
