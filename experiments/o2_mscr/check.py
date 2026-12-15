from mscr import *
from experiments.o2_architecture.model import O2

torch.set_num_threads(1)
torch.manual_seed(0)
for ds in ('f1','f4'):
    q=torch.cat(list(torch.load(TV/f'{ds}.pt',weights_only=True).values()),1)
    print(ds,hashlib.sha256(q.numpy().tobytes()).hexdigest(),read(BASE/f'O2_M3ED_{ds.upper()}Peak_20261214/peak1.0_0/config.json')['target_sha256'])
x=torch.tensor([[0.,0.,.6],[0.,math.log(2),.1],[.1,.3,.6]],requires_grad=True)
a=torch.tensor([[1,1,0],[1,1,1],[1,1,0]],dtype=torch.bool)
best=torch.tensor([0.,1.2,3.])
torch.testing.assert_close(gate_weight('M1',best,x,a),torch.sigmoid(5*(best-1.2)))
torch.testing.assert_close(gate_weight('M3',best,x,a),torch.ones(3))
g=gate_weight('M4',best,x,a)
torch.testing.assert_close(g,torch.tensor([0.,1.,.2/math.log(2)]))
assert not g.requires_grad
torch.testing.assert_close(gate_weight("M4_nodetach",best,x,a),g)
net=O2('m3ed').cuda()
reg=Regularizer(42,2,sys.argv[1] if len(sys.argv)>1 else "M1")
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
assert all(p.grad is None for p in net.parameters())
probe_grads = [p.grad.clone() for p in reg.probes.parameters()]
loss.backward()
for old, p in zip(probe_grads, reg.probes.parameters()):
    torch.testing.assert_close(p.grad, old)
for proj in net.projections.values():
    grad = proj[1].weight.grad
    if reg.group in ('M5','M7','M8','M7_light','M4_nodetach'):
        assert grad is not None and grad.isfinite().all() and grad.norm()>0
    else:
        assert grad is None
if reg.group == 'M4_nodetach':
    assert 0 < reg.stats[0][6] < reg.stats[0][-1]
elif reg.group in PROJECTION:
    assert reg.stats[0][6] == reg.stats[0][-1]
assert net.classifier.weight.grad.isfinite().all() and net.classifier.weight.grad.norm()>0
assert reg.batch is None and net.blocks.training
print('ok',loss.item())
