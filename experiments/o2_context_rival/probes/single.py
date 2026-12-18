from pathlib import Path
import sys,os
dest=Path.cwd()
os.chdir(dest.parent/'O2_KDViews_20261214')
sys.path.insert(0,str(Path.cwd()))
from experiments.o2_seedkd.views import *
torch.set_num_threads(1)
ds=sys.argv[1]
a=np.load(dest/(ds+'.npz'))
ps=[]
with torch.no_grad():
 for net,data,ref,path in inputs(ds):
    out=[]
    for b in data:
        m=b['umask'].bool()
        batch={k:b[k][m].unsqueeze(1) for k in ('t','a','v','umask','qmask')}
        z=net(batch)
        if isinstance(z,dict):z=z['logits']
        out.append(z[:,0].softmax(-1))
    p=torch.cat(out).numpy()
    ix=np.r_[0,a['lengths'].cumsum()[:-1]]
    np.testing.assert_allclose(p[ix],a['p'][len(ps),ix],atol=3e-5)
    ps.append(p)
np.save(dest/(ds+'_single.npy'),ps)
print('verified',ds)
