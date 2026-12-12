import torch
from step import feasible
torch.manual_seed(0)
for r,h in [([1.,0.],[1.,0.]),([1.,0.],[-1.,0.]),([0.,0.],[0.,1.]),([1.,0.],[-1.,1.])]:
    for x in ([1.,-2.],[-3.,-2.],[1.,3.]):
        a,b,d=map(torch.tensor,(r,h,x))
        s=feasible(d,a,b)
        assert (s@a)>=-1e-6 and (s@b)>=-1e-6
        assert s.norm()<=d.norm()+1e-6
for _ in range(100):
    d,r,h=torch.randn(3,30)
    s=feasible(d,r,h)
    assert min(s@r,s@h)>=-1e-5 and abs((s-d)@s)<1e-5
    torch.testing.assert_close(s,feasible(d,h,r))
print('step checks passed')
