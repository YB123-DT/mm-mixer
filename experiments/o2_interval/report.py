import torch,json,numpy as np
from pathlib import Path
for ds in ['iemocap','meld']:
    src=Path('../O2_CountPure1219')/ds/'1'
    ref=torch.load(src/(ds+'.pt'),weights_only=False,map_location='cpu')
    cur=torch.load(ds+'.pt',weights_only=True)
    p,y=[torch.cat(v) for v in zip(*ref.values())]
    x=torch.cat(list(cur.values()))
    i=torch.arange(len(y))
    r=p.scatter(1,y[:,None],-1).argmax(1)
    mass=p[i,y]+p[i,r]
    a=p[i,y]
    b=mass*x[i,y]/(x[i,y]+x[i,r]).clamp_min(1e-30)
    width=(a-b).abs()
    print(ds,'N, mean, median, >.05, current endpoint lower by >.05',len(y),width.mean().item(),width.median().item(),(width>.05).float().mean().item(),(a-b>.05).float().mean().item())
    for mode in ['base','middle','interval','three']:
        scores=[]
        for s in [0,1,42]:
            d=Path(ds)/mode/str(s)
            if mode=='base':d=src/str(s)
            if mode=='three':d=Path('../O2_KDHigh_20261213')/ds/'T1_A1'
            if mode!='three' and not (d/'verified').exists():continue
            run=d/f'runs/{ds}_O2_seed{s}'
            h=json.loads((run/'history.json').read_text())
            best=json.loads((run/'best_test_metrics.json').read_text())
            assert len(h)==(100 if ds=='iemocap' else 50)
            assert best['weighted_f1']==max(v['weighted_f1'] for v in h)
            scores.append(100*best['weighted_f1'])
        if len(scores)==3:print(mode,np.round(scores,4),round(np.mean(scores),4),round(np.std(scores,ddof=1),4))
