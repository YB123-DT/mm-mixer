from mscr import *
from experiments.o2_architecture.model import O2

torch.set_num_threads(1)
torch.manual_seed(0)
for ds in ('f1','f4'):
    q=torch.cat(list(torch.load(TV/f'{ds}.pt',weights_only=True).values()),1)
    print(ds,hashlib.sha256(q.numpy().tobytes()).hexdigest(),read(BASE/f'O2_M3ED_{ds.upper()}Peak_20261214/peak1.0_0/config.json')['target_sha256'])
net=O2('m3ed').cuda()
reg=Regularizer(42,2)
reg.attach(net)
v=torch.tensor([[1,1,0],[1,1,1]],device='cuda').bool()
b={k:torch.randn(2,3,d,device='cuda') for k,d in zip('tav',[768,1024,342])}
b['v'][0,0]=0
b.update(umask=v,qmask=torch.ones(2,3,1,device='cuda'))
net(b)
h,a,_=reg.batch
for i in range(3):
    x=permute(h,a,i,reg.rng)
    assert torch.equal(x[~a],h[~a])
    torch.testing.assert_close(x[:,:,i][a[:,:,i]].sort(0).values,h[:,:,i][a[:,:,i]].sort(0).values)
loss=reg(torch.zeros_like(v,dtype=torch.long),v)
loss.backward()
assert all(p.grad is None for p in net.projections.parameters())
assert net.classifier.weight.grad.isfinite().all() and net.classifier.weight.grad.norm()>0
assert reg.batch is None and net.blocks.training
print('ok',loss.item())
