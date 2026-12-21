import os,sys
from pathlib import Path
import torch,numpy as np
root=Path.cwd()
arc=root.parent/'O2_KDHigh_20261213/iemocap'
sys.path[:0]=[str(arc/'code'),str(arc)]
import kd
torch.set_num_threads(1)
os.chdir(arc/'T1_A1')
with torch.no_grad():
 for seed in kd.SEEDS:
    cfg=kd.setup('iemocap',seed)
    b,=list(kd.loader(cfg,'test'))
    m=b['umask'].bool()
    single={k:b[k][m].unsqueeze(1) for k in ('t','a','v','umask','qmask')}
    for name,path in [('KL',Path.cwd()),('soft',root.parent/'O2_Pairing1219'/str(seed)),('hard',root/str(seed))]:
        if name!='KL':assert (path/'verified').exists()
        net=kd.reload_model(cfg,path/f'runs/iemocap_O2_seed{seed}/best_test.pt')
        p=net(b)['logits'][m].softmax(-1)
        s=net(single)['logits'][:,0].softmax(-1)
        torch.testing.assert_close(p[m.sum(1).cumsum(0)-m.sum(1)],s[m.sum(1).cumsum(0)-m.sum(1)],atol=3e-5,rtol=0)
        np.savez(root/f'{name}_{seed}.npz',p=p.numpy(),s=s.numpy(),y=b['labels'][m].numpy())
