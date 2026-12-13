"""Compare fixed T=1, alpha=1 students with O2, without training or selection."""
from pathlib import Path
import csv
import json
import torch
import numpy as np
from sklearn.metrics import f1_score


def read(p):
    return json.loads(p.read_text())


def pct(a):
    return 100*a.mean() if len(a) else None


def diagnose(ds):
    d=Path(ds)
    old,new=[],[]
    names=read(d/'base'/f'{ds}_O2_seed0/config.json')['classes']
    for s in (0,1,42):
        for root,bank in [('base',old),('T1_A1/runs',new)]:
            folder=d/root/f'{ds}_O2_seed{s}'
            ref=read(folder/'best_test_predictions.json')
            cfg=read(folder/'config.json')
            if bank is new:
                assert cfg['training']['kd_alpha']==cfg['training']['kd_meta']['temperature']==1
            assert cfg['classes']==names
            if not old:
                y=np.array(ref['labels'])
                ids=cfg['test_dialogue_ids']
            assert ids==cfg['test_dialogue_ids'] and np.array_equal(y,ref['labels'])
            bank.append(np.array(ref['predictions']))
            assert abs(f1_score(y,bank[-1],average='weighted')-ref['weighted_f1'])<1e-8
    old,new=map(np.stack,(old,new))
    train=torch.load(d/'original'/f'{ds}.pt',map_location='cpu',weights_only=False)
    assert list(train)==cfg['train_dialogue_ids'] and not set(train).intersection(ids)
    p,ty=map(lambda a:torch.cat(a).numpy(),zip(*train.values()))
    te=p.argmax(1)
    hard=old!=y
    agree=np.all(old==old[0],axis=0)
    print(ds,'label,pct,train_teacher_recall,to_neutral,O2,pure,delta,contribution,fix,break')
    for i,label in enumerate(names):
        a,b=[np.mean([f1_score(y,z,average=None)[i]*100 for z in m]) for m in (old,new)]
        mask=y==i
        rows.append(dict(dataset=ds,label=label,test_n=int(mask.sum()),train_n=int((ty==i).sum()),
                         train_teacher_recall=pct(te[ty==i]==i),train_teacher_neutral=pct(te[ty==i]==names.index('neutral')),
                         O2=a,pure=b,delta=b-a,contribution=(b-a)*mask.mean(),
                         fixed=int((mask&hard&(new==y)).sum()),broken=int((mask&~hard&(new!=y)).sum())))
        print(label,*[round(float(x),3) for x in list(rows[-1].values())[2:]])
    neutral=names.index('neutral')
    for label,mask in [('all',np.ones_like(agree)),('neutral',y==neutral),('other',y!=neutral),
                       ('fear_sad_disgust',np.isin(y,[i for i,v in enumerate(names) if v in ('fear','sadness','disgust')]))]:
        wrong=mask&hard.all(0)
        unanimous=wrong&agree
        same_neutral=wrong&(old==neutral).all(0)
        r=dict(dataset=ds,group=label,n=int(mask.sum()),all_wrong=int(wrong.sum()),
               unanimous_wrong=int(unanimous.sum()),unanimous_neutral=int(same_neutral.sum()),
               recovered=int((wrong&(new==y)).sum()))
        errors.append(r)
        print(r)
    for name,mask in [('all',np.ones_like(agree)),('agree',agree),('disagree',~agree),
                      ('all_wrong',hard.all(0)),('all_right',~hard.any(0)),('mixed',hard.any(0)&~hard.all(0))]:
        r=dict(dataset=ds,group=name,n=int(mask.sum()),old_acc=pct(old[:,mask]==y[mask]),new_acc=pct(new[:,mask]==y[mask]),
               fixed=int((mask&hard&(new==y)).sum()),broken=int((mask&~hard&(new!=y)).sum()),
               changes=int((mask&(old!=new)).sum()))
        flips.append(r)
        print(name,*[round(float(v),3) for v in list(r.values())[2:]])
    print('teacher train acc',pct(te==ty),'test macro',*[np.mean([f1_score(y,z,average='macro')*100 for z in m]) for m in (old,new)])
    print('seed flips',[(int((h&(z==y)).sum()),int((~h&(z!=y)).sum())) for h,z in zip(hard,new)])


rows,flips,errors=[],[],[]
for dataset in ('iemocap','meld'):
    diagnose(dataset)
for name,table in [('class_delta',rows),('flips',flips),('errors',errors)]:
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(table)
