import torch
from motion import motion
from torch.nn.functional import one_hot

z = torch.zeros(1, 4, 3, requires_grad=True)
p = torch.tensor([[[[.2,.7,.1]],[[.1,.1,.8]],[[.7,.2,.1]],[[0.,0.,0.]]]])
y = torch.zeros(1,4,dtype=torch.long)
v = torch.tensor([[True,True,True,False]])
s = one_hot(torch.tensor([[0,1,0,0]]))
assert motion(z,y,v,s,p).item() > 0
assert motion(z,y,v & False,s,p).item() == 0
motion(z,y,v,s,p).backward()
assert z.grad[0,2,0]<0 and z.grad[0,0,0]>0
assert not z.grad[0,[1,3]].any()
torch.testing.assert_close(z.grad.sum(1),torch.zeros(1,3))
print('motion OK')

# Same mean distribution at both turns, different teacher trajectories.
def gradient(values):
    logits = torch.zeros_like(z, requires_grad=True)
    loss = motion(logits, y, v, s, values)
    return torch.autograd.grad(loss, logits)[0]

paths = p.expand(-1,-1,3,-1).clone()
paths[0,0] = torch.tensor([[.1,.8,.1],[.2,.7,.1],[.3,.6,.1]])
paths[0,2] = torch.tensor([[.6,.3,.1],[.7,.2,.1],[.8,.1,.1]])
swapped = paths.clone()
swapped[0,0] = paths[0,0].flip(0)
torch.testing.assert_close(paths.mean(2), swapped.mean(2))
assert not torch.allclose(gradient(paths),gradient(swapped))
torch.testing.assert_close(gradient(paths),gradient(paths.flip(2)))
print('trajectory sensitivity OK')
