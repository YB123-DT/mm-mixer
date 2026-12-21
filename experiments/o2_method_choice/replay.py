import os,sys,json,hashlib
from pathlib import Path
import torch,numpy as np
from sklearn.metrics import f1_score
torch.set_num_threads(1)
torch.set_grad_enabled(False)
root=Path.cwd()
base=root.parent
ds=sys.argv[1]
if ds=='f4':
    sys.path.insert(0,str(base/'O2_ZKD_20261215'))
    from experiments.o2_m3ed import run
    raw=base.parent/'datasets/M3ED/official'
    cfg=json.load(open(base/'O2_M3ED_F4Peak_20261214/peak1.0_0/config.json'))
    rows=list(run.batches(run.load(raw,raw/cfg['pickle'])['test'],'cpu'))
    net=run.O2('m3ed').eval()
else:
    arc=base/'O2_KDHigh_20261213/iemocap'
    sys.path[:0]=[str(arc/'code'),str(arc)]
    import kd
    os.chdir(arc/'T1_A1')
for seed in (0,1,42):
    if ds=='iemocap':
        cfg=kd.setup(ds,seed)
        rows=list(enumerate(kd.loader(cfg,'test')))
    for method in ['K4','K5','K6','K7','Z1','Z2','Z3']:
        folder='O2_ZKD_20261215' if method.startswith('Z') else ('O2_Matched_20261215' if method=='K7' else 'O2_Shuffle_20261214')
        path=base/folder/f'{ds}_{method}_{seed}'
        if ds=='iemocap':
            path=path/f'runs/iemocap_O2_seed{seed}'
            cp=path/'best_test.pt'
            net=kd.reload_model(cfg,cp).eval()
            wf=100*json.load(open(path/'best_test_metrics.json'))['weighted_f1']
        else:
            cp=path/'best.pt'
            net.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
            wf=json.load(open(path/'metrics.json'))['test']['wf1']
        out=[]
        for _,b in rows:
            m=b['umask'].bool()
            single={k:b[k][m].unsqueeze(1) for k in ('t','a','v','umask','qmask')}
            def forward(x):
                z=net(x)
                return (z['logits'] if ds=='iemocap' else z).softmax(-1)
            p=forward(b)[m]
            s=forward(single)[:,0]
            lengths=m.sum(1)
            ix=lengths.cumsum(0)-lengths
            torch.testing.assert_close(p[ix],s[ix],atol=3e-5,rtol=0)
            out.append((p,s,b['labels' if ds=='iemocap' else 'y'][m],lengths))
        p,s,y,l=[torch.cat(t).numpy() for t in zip(*out)]
        actual=100*f1_score(y,p.argmax(1),average='weighted')
        assert abs(actual-wf)<1e-4,(actual,wf)
        print(ds,method,seed,actual,hashlib.sha256(cp.read_bytes()).hexdigest(),flush=True)
        np.savez(root/f'{ds}_{method}_{seed}.npz',p=p,s=s,y=y,lengths=l)
