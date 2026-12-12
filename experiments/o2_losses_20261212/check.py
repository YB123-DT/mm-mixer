import torch
from torch.nn.functional import cross_entropy
from objectives import nearest,objective
torch.set_num_threads(1)
w=torch.tensor([[0.,0.],[1.,0.],[0.,10.]],requires_grad=True)
z=torch.tensor([[2.,1.,0.],[2.,0.,-3.]],requires_grad=True)
torch.testing.assert_close(nearest(z,w),torch.tensor([.2,.5]))
y=torch.tensor([0,1])
p=torch.tensor([.6,.3,.1])
a=dict(method='DARTS',warmup=2,epochs=5,hi=.7,lo=.3,lambda_correct=1.)
ce=cross_entropy(z,y)
torch.testing.assert_close(objective(z,y,w,p,dict(method='LA',tau=.25),1),cross_entropy(z+.25*p.log(),y))
for e,extra in [(2,0),(3,.25+2*.04),(5,.25+3*.04)]:
    torch.testing.assert_close(objective(z,y,w,p,a,e),ce+extra)
for labels in (y,torch.zeros_like(y),torch.ones_like(y)):
    grads=torch.autograd.grad(objective(z,labels,w,p,a,4),(z,w))
    assert all(g.isfinite().all() and g.abs().sum()>0 for g in grads)
print('LA and DARTS verified')
