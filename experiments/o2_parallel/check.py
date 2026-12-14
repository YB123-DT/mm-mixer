import torch
from .model import ParallelO2, O2

torch.manual_seed(0)
b = {k:torch.randn(2,5,d) for k,d in zip('tav',(1024,300,342))}
b['umask'] = torch.tensor([[1]*5,[1,1,1,0,0]],dtype=torch.bool)
b['qmask'] = torch.eye(2)[torch.arange(5)%2].expand(2,-1,-1)
b['v'][0,2] = 0
net = ParallelO2('meld','fr').eval()
x,_ = net.streams(b)
for i,j in [(0,4),(1,0)]:
    v = b['t'].clone()
    v[:,j] *= -1
    y,_ = net.streams(dict(b,t=v))
    torch.testing.assert_close(x[i][:,2],y[i][:,2])
    assert not torch.allclose(x[1-i][0,2],y[1-i][0,2])
for h in x:
    assert not h[1,3:].any() and not h[0,2,512:].any()
ref = O2('meld').eval()
past = ParallelO2('meld','past').eval()
past.load_state_dict(ref.state_dict())
torch.testing.assert_close(ref(b),past(b))
net.train()
opt = torch.optim.AdamW(net.parameters())
weights = [path[0].temporal.qkv.weight for path in [net.blocks,net.second]]
assert weights[0].data_ptr()!=weights[1].data_ptr()
old = [w.detach().clone() for w in weights]
net(b).square().mean().backward()
assert all(torch.isfinite(w.grad).all() and w.grad.abs().sum()>0 for w in weights)
opt.step()
assert all(not torch.equal(a,w) for a,w in zip(old,weights))
print('direction, masking, parity and gradient checks passed')
for mode in ('past384','both384'):
    wide = ParallelO2('meld',mode).eval()
    assert wide.classifier.in_features == 1152
    z = wide(b)
    assert torch.isfinite(z).all() and not z[1,3:].any()
    perturbed = b['a'].clone()
    perturbed[0,4] *= -1
    changed = wide(dict(b,a=perturbed))
    assert torch.allclose(z[0,2],changed[0,2]) == (mode=='past384')
    z.square().mean().backward()
    grad = wide.blocks[0].temporal.qkv.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum()>0
print('width checks passed')
