from pathlib import Path
import sys,os
dest=Path.cwd()
os.chdir(dest.parent/'O2_KDViews_20261214')
sys.path.insert(0,str(Path.cwd()))
from experiments.o2_seedkd.views import *
torch.set_num_threads(1)
ds=sys.argv[1]
ps=[]
with torch.no_grad():
 for net,data,ref,path in inputs(ds):
    y=torch.cat([b['labels'][b['umask'].bool()] for b in data]).numpy()
    sp=torch.cat([b['qmask'].float().argmax(-1)[b['umask'].bool()] for b in data]).numpy()
    out=[]
    for b in data:
        z=net(b)
        if isinstance(z,dict):z=z['logits']
        out.append(z[b['umask'].bool()].softmax(-1))
    p=torch.cat(out).numpy()
    f=wf(y,p.argmax(1))
    print(ds,path,f,flush=True)
    if 'predictions' in ref:np.testing.assert_array_equal(p.argmax(1),ref['predictions'])
    else:assert min(abs(f-ref['wf1']),abs(f-100*ref['wf1']))<.01
    ps.append(p)
ts=[]
for i,k in enumerate(SEEDS):
    x=np.load(dest.parent/'O2_Redundancy_20261215'/f'{ds}_{k}_test.npz')
    np.testing.assert_array_equal(x['y'],y)
    np.testing.assert_allclose(x['p'][:,0],ps[i],atol=2e-5)
    ts.append(x['p'])
np.savez(dest/(ds+'.npz'),p=ps,s=sp,y=y,lengths=x['lengths'],views=ts)
