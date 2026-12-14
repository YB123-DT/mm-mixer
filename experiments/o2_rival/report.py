"""Compare the same fixed student seeds at each run's recorded test WF1 peak."""
import csv
import json
from pathlib import Path
import statistics
import sys

import numpy as np
from sklearn.metrics import f1_score
import kd


def read(p):
    return json.loads(p.read_text())


def save(name,rows):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


rows,summary,groups,paired=[],[],[],[]
for ds in (sys.argv[1:] or ['iemocap','meld']):
    base=Path('../O2_KDHigh_20261213',ds)
    cfg=read(base/'base'/f'{ds}_O2_seed0/config.json')
    meta=read(base/'T1_A1'/(ds+'.json'))
    labels=[y[m].numpy() for b in kd.loader(cfg,'test') for y,m in zip(b['labels'],b['umask'])]
    starts=np.cumsum([0]+list(map(len,labels[:-1])))
    y=np.concatenate(labels)
    c=len(cfg['classes'])
    assert len(starts)==len(cfg['test_dialogue_ids'])
    weights=np.random.default_rng(20261214).multinomial(len(labels),np.full(len(labels),1/len(labels)),size=3000)
    pred,boot,means={},{},{}
    for mode in ('ce','full','pool','mass','partial'):
        bank,scores,cm=[],[],[]
        for s in kd.SEEDS:
            job=Path(f'{ds}_{mode}_{s}')
            root={'ce':base/'base','full':base/'T1_A1/runs'}.get(mode,job/'runs')
            d=root/f'{ds}_O2_seed{s}'
            run=read(d/'config.json')
            assert all(run[k]==cfg[k] for k in ('model','classes','parameter_count','test_dialogue_ids','train_dialogue_ids','pickle_sha256'))
            args=run['training']
            assert args['seed']==s and all(args[k]==cfg['training'][k] for k in ('lr','lr_scheduler','weight_decay','batch_size','epochs'))
            if mode!='ce':
                info=args['kd_meta']
                assert args['kd_alpha']==info['temperature']==1 and info['teachers']==meta['teachers']
                assert info.get('source_cache',info['cache'])==meta['cache']
                if mode!='full':
                    assert (job/'verified').exists() and info==read(job/(ds+'.json')) and info['method']==mode
            r=read(d/'best_test_predictions.json')
            hist=read(d/'history.json')
            epoch=read(d/'best_test_metrics.json')['epoch']
            assert len(hist)==args['epochs'] and np.array_equal(y,r['labels'])
            assert r['weighted_f1']==max(t['weighted_f1'] for t in hist)==hist[epoch-1]['weighted_f1']
            z=np.array(r['predictions'])
            assert abs(f1_score(y,z,average='weighted')-r['weighted_f1'])<1e-8
            scores.append(100*r['weighted_f1'])
            bank.append(z==y)
            cm.append(np.add.reduceat(np.eye(c*c)[y*c+z],starts,axis=0))
            rows.append(dict(dataset=ds,mode=mode,seed=s,epoch=epoch,wf1=scores[-1],acc=100*(z==y).mean()))
        pred[mode]=np.stack(bank)
        mat=(weights@np.stack(cm,axis=1).reshape(len(labels),-1)).reshape(-1,3,c,c)
        support=mat.sum(-1)
        f=2*mat.diagonal(axis1=-2,axis2=-1)/np.maximum(support+mat.sum(-2),1)
        boot[mode]=100*((f*support).sum(-1)/support.sum(-1)).mean(1)
        means[mode]=statistics.mean(scores)
        summary.append(dict(dataset=ds,mode=mode,seed0=scores[0],seed1=scores[1],seed42=scores[2],
                            mean=means[mode],sd=statistics.stdev(scores)))
    for a,b in [('pool','full'),('mass','full'),('partial','full'),('pool','mass'),('partial','pool')]:
        low,high=np.percentile(boot[a]-boot[b],[2.5,97.5])
        paired.append(dict(dataset=ds,a=a,b=b,delta=means[a]-means[b],low=low,high=high))
    for count in range(4):
        mask=pred['ce'].sum(0)==count
        groups.append(dict(dataset=ds,correct_teachers=count,n=mask.sum(),**{k:int(v[:,mask].sum()) for k,v in pred.items()}))
for key,table in [('summary',summary),('peaks',rows),('groups',groups),('paired',paired)]:
    save(key,table)
