"""Exact class-mass-preserving null for full distribution KD."""
import torch,sys,json,hashlib
from pathlib import Path
torch.set_num_threads(1)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
ds=sys.argv[1]
base=Path('../O2_KDHigh_20261213')/ds/'T1_A1'
meta=json.loads((base/(ds+'.json')).read_text())
assert digest(base/(ds+'.pt'))==meta['cache']
bank=torch.load(base/(ds+'.pt'),weights_only=False,map_location='cpu')
y=torch.cat([r[1] for r in bank.values()])
p=torch.cat([r[0] for r in bank.values()]).double()
hot=torch.nn.functional.one_hot(y,p.size(-1))
r=p*(1-hot)
mass=r.sum(1)
assert (mass>0).all()
for mode in ['class','confidence']:
    key=y if mode=='class' else y*100+((p*hot).sum(1)*50).long()
    sums=torch.zeros(int(key.max())+1,p.size(1),dtype=p.dtype).index_add_(0,key,r)
    null=sums[key]/sums[key].sum(1,keepdim=True)*mass[:,None]+p*hot
    torch.testing.assert_close((null*hot).sum(1),(p*hot).sum(1),rtol=0,atol=0)
    torch.testing.assert_close(torch.zeros_like(sums).index_add_(0,key,null*(1-hot)),sums,rtol=1e-10,atol=1e-10)
    torch.testing.assert_close(null.sum(1),torch.ones_like(mass),rtol=1e-6,atol=1e-6)
    assert null.min()>=0
    print(ds,mode,len(key.unique()),'TV',.5*(null-p).abs().sum(1).mean().item())
    d=Path(ds)/mode
    d.mkdir()
    tmp=d/(ds+'.pt')
    torch.save({k:(z,bank[k][1]) for k,z in zip(bank,null.float().split([len(x[1]) for x in bank.values()]))},tmp)
    (d/(ds+'.json')).write_text(json.dumps(dict(temperature=1.,alpha=1.,teachers=meta['teachers'],cache=digest(tmp),method=mode)))
