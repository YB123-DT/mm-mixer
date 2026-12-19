import sys,os
from pathlib import Path
import torch,numpy as np
torch.set_num_threads(1)
root=Path.cwd()
ds=sys.argv[1]
arc=root.parent/'O2_KDHigh_20261213'/ds
sys.path[:0]=[str(arc/'code'),str(arc)]
import kd
os.chdir(arc)
archive=root.parent/'O2_Diagnostic_1218'
a=np.load(archive/(ds+'.npz'))
loader=list(kd.loader(kd.setup(ds,0),'test'))
np.testing.assert_array_equal(torch.cat([b['labels'][b['umask']] for b in loader]),a['y'])
first=np.r_[0,a['lengths'].cumsum()[:-1]]
out={}
with torch.no_grad():
 for scale in ['confidence','1']:
    full=[];single=[]
    for k,seed in enumerate([0,1,42]):
        base=arc/'T1_A1' if scale=='1' else root.parent/'O2_CountPure1219'/ds/scale/str(seed)
        if scale!='1':assert (base/'verified').exists()
        d=base/f'runs/{ds}_O2_seed{seed}'
        net=kd.reload_model(kd.read(d/'config.json'),d/'best_test.pt')
        ps=[];ss=[]
        for b in loader:
            m=b['umask']
            single_b={key:b[key][m].unsqueeze(1) for key in ['t','a','v','qmask','umask']}
            ps.append(net(b)['logits'][m].softmax(-1))
            ss.append(net(single_b)['logits'][:,0].softmax(-1))
        p=torch.cat(ps).numpy()
        s=torch.cat(ss).numpy()
        np.testing.assert_array_equal(p.argmax(-1),kd.read(d/'best_test_predictions.json')['predictions'])
        np.testing.assert_allclose(p[first],s[first],atol=3e-5)
        if scale=='1':np.testing.assert_allclose(p,a['p'][k+3],atol=3e-5)
        full.append(p);single.append(s)
    out[scale]=np.stack([full,single])
np.savez(root/(ds+'.npz'),**out)
print('verified',ds)
