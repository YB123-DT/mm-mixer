from mnl import *
from experiments.o2_architecture.model import O2

torch.set_num_threads(1)
torch.manual_seed(1)
z=torch.tensor([[[4.,1.,0.],[1.,2.,0.],[0.,0.,3.]]],requires_grad=True)
f=torch.tensor([[1.,2.,0.]],requires_grad=True)
y=torch.tensor([0])
a=torch.tensor([[True,True,False]])
aux,extra,neg,e=components(z,f,y,a)
assert e.sum()==1 and e[0,0,1]
p=z[0,0].detach().softmax(-1)
q=z[0,1].log_softmax(-1)
torch.testing.assert_close(extra+.7*neg,(-q[0]-.7*p@q+.7*p[0]*q[0])/3)
neg.backward()
assert z.grad[0,1,0]>0 and not z.grad[0,0].any() and not z.grad[0,2].any() and f.grad is None
assert not components(z,f,y,torch.tensor([[True,False,False]]))[3].any()
net=O2('m3ed_is10').cuda()
reg=Context('N3')
reg.attach(net)
b={k:torch.randn(2,4,d,device='cuda') for k,d in zip('tav',[768,1582,342])}
b.update(umask=torch.tensor([[1,1,1,0],[1,1,1,1]],device='cuda').bool(),qmask=torch.ones(2,4,1,device='cuda'),y=torch.zeros(2,4,dtype=torch.long,device='cuda'))
b['v'][0,0]=0
net.eval()
reg.collect=True
with torch.no_grad():
    net(b)
    h,a=reg.context()
    assert not a[0,0,2] and not a[0,3].any()
    net(dict(b,a=-b['a']))
    torch.testing.assert_close(h[:,:,[0,2]],reg.context()[0][:,:,[0,2]])
    t=b['t'].clone()
    t[:,2:]*=-1
    net(dict(b,t=t))
    torch.testing.assert_close(h[:,:2],reg.context()[0][:,:2])
reg.collect=False
net.train()
net(b)
reg(b['y'],b['umask']).backward()
for block in net.blocks:
    assert all(x.grad is None for x in block.modality.parameters())
    assert block.temporal.qkv.weight.grad.norm()>0 and block.ffn[0].weight.grad.norm()>0
assert all(p.grad.isfinite().all() for p in net.context_heads.parameters())
print('ok')
