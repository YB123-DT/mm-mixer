"""Reload and compare all students, including the held-fixed one-correct teacher subset."""
from pathlib import Path
import json
import sys
import os
from statistics import mean,stdev
import torch
from sklearn.metrics import f1_score

root=Path.cwd()
ds=sys.argv[1]
seeds=(0,1,42)
m3=ds.startswith('f')
base=root.parent/('O2_M3ED_20261213' if m3 else 'O2_KDHigh_20261213')/ds


def read(path):
    return json.loads(path.read_text())


if m3:
    from experiments.o2_m3ed.run import load,batches,O2
    source=Path('/data2/yb/datasets/M3ED/official')
    data=load(source,source/read(base/'config.json')['pickle'])
    cases=[dict(b,labels=b['y']) for _,b in batches(data['test'],'cpu')]
else:
    sys.path.insert(0,str(base/'code'))
    from . import kd
    os.chdir(base)
    cfg=kd.setup(ds,0)
    cases=list(kd.loader(cfg,'test'))
y=torch.cat([b['labels'][b['umask'].bool()] for b in cases])


@torch.inference_mode()
def evaluate(mode,s):
    if m3:
        d=base/f'{mode}_{s}' if mode in ('ce','kd') else root/ds/mode/str(s)
        model=O2('m3ed_is10' if ds=='f1' else 'm3ed')
        model.load_state_dict(torch.load(d/'best.pt',map_location='cpu',weights_only=True))
        ref=read(d/'metrics.json')
        assert len(ref['val'])==50 and ref['epoch']==1+max(range(50),key=lambda j:ref['val'][j]['wf1'])
        wf=ref['test']['wf1']
    else:
        parent={'ce':base/'base','kd':base/'T1_A1/runs'}.get(mode,root/ds/mode/'runs')
        d=parent/f'{ds}_O2_seed{s}'
        model=kd.reload_model(cfg,d/'best_test.pt')
        ref=read(d/'best_test_metrics.json')
        assert read(d/'status.json')['state']=='complete'
        assert len(read(d/'history.json'))==cfg['training']['epochs']
        wf=100*ref['weighted_f1']
    model.eval()
    out=[]
    for b in cases:
        z=model(b)
        if not m3:
            z=z['logits']
        out.append(z[b['umask'].bool()].argmax(-1))
    pred=torch.cat(out)
    assert abs(100*f1_score(y,pred,average='weighted')-wf)<1e-6
    return dict(seed=s,epoch=ref['epoch'],wf1=wf,acc=100*(y==pred).double().mean().item()),pred==y


result=dict(train=read(root/f'{ds}.json'),selection='val' if m3 else 'test_peak')
for mode in ('ce','kd','mass','vote'):
    records,ok=zip(*(evaluate(mode,s) for s in seeds))
    if mode=='ce':
        selected=torch.stack(ok).sum(0)==1
        result['one_correct_n']=int(selected.sum())
    for r,c in zip(records,ok):
        r['one_correct_hits']=int(c[selected].sum())
    vals=[r['wf1'] for r in records]
    result[mode]=dict(runs=records,mean=mean(vals),sd=stdev(vals),
                      one_correct_acc=100*mean(r['one_correct_hits'] for r in records)/int(selected.sum()))
    print(ds,mode,*[round(z,3) for z in (*vals,mean(vals),result[mode]['one_correct_acc'])])
(root/f'{ds}_results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
