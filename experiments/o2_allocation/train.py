import os,sys,json
from pathlib import Path
import torch
from allocation import terms
root=Path.cwd()
ds,scale,seed=sys.argv[1:]
seed=int(seed)
arc=root.parent/'O2_KDHigh_20261213'/ds
sys.path[:0]=[str(arc/'code'),str(arc)]
import kd
kd.ALPHA=1.
torch.set_num_threads(1)
job=root/ds/scale/str(seed)
job.mkdir(parents=True)
os.chdir(job)
for name in ['base','code','source_commit.txt',ds+'.pt',ds+'.json']:
    Path(name).symlink_to(arc/'T1_A1'/name)
orig=kd.distill
def loss(output,labels,auxiliary_weight,class_weights=None):
    base=orig(output,labels,auxiliary_weight,class_weights)['loss']
    m,q=output['target']
    z=output['logits'][m]
    t=terms(z,q,labels[m])
    return {'loss':base+(float(scale)-1)*t[2].to(base.dtype)}
kd.run('check',ds,seed)
cfg=kd.setup(ds,seed)
b=next(iter(kd.loader(cfg,'train')))
m=b['umask']
bank=torch.load(ds+'.pt',weights_only=False)
q=torch.cat([bank[k][0] for k in b['dialogue_ids']])
z=torch.randn(*m.shape,q.size(1),requires_grad=True)
out={'logits':z,'target':(m,q)}
y=b['labels']
val=loss(out,y,0)['loss']
t=terms(z[m],q,y[m])
torch.testing.assert_close(val.double(),t[0]+t[1]+float(scale)*t[2],atol=2e-6,rtol=1e-5)
g=torch.autograd.grad(val,z)[0]
assert torch.isfinite(g).all() and not g[~m].any() and g[m].norm()>0
Path('allocation.json').write_text(json.dumps(dict(seed=seed,scale=float(scale),cache=kd.digest(ds+'.pt'),source=kd.digest(root/'allocation.py'),train=kd.digest(root/'train.py'))))
kd.distill=loss
kd.run('train',ds,seed)
kd.run('verify',ds,seed)
Path('verified').touch()
