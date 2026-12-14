"""Run in snapshot root after independent CPU verification."""
import csv
import json
import statistics
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score


def read(p):
    return json.loads(p.read_text())


def save(name,rows):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


rows,summary,groups=[],[],[]
for ds in ('iemocap','meld'):
    meta=read(Path(ds,ds+'.json'))
    ref=Path('../O2_KDHigh_20261213',ds)
    configs=read(ref/'base'/f'{ds}_O2_seed0/config.json')
    pred={}
    for mode,root in [('ce',ref/'base'),('full',ref/'T1_A1/runs'),('uniform',Path(ds,'runs'))]:
        bank=[]
        scores=[]
        for s in (0,1,42):
            d=root/f'{ds}_O2_seed{s}'
            if mode=='uniform':
                assert Path(ds,f'{s}.verified').exists()
            cfg=read(d/'config.json')
            assert all(cfg[k]==configs[k] for k in ('model','test_dialogue_ids','train_dialogue_ids','pickle_sha256','classes'))
            args=cfg['training']
            assert args['seed']==s
            assert all(args[k]==configs['training'][k] for k in ('lr','batch_size','lr_scheduler','epochs','weight_decay'))
            if mode!='ce':
                info=args['kd_meta']
                assert info['cache']==meta['cache' if mode=='uniform' else 'source_cache']
                assert info['teachers']==meta['teachers'] and args['kd_alpha']==info['temperature']==1
            r=read(d/'best_test_predictions.json')
            history=read(d/'history.json')
            epoch=read(d/'best_test_metrics.json')['epoch']
            assert len(history)==args['epochs']
            assert max(x['weighted_f1'] for x in history)==r['weighted_f1']==history[epoch-1]['weighted_f1']
            if mode=='ce' and s==0:
                y=np.array(r['labels'])
            assert np.array_equal(y,r['labels'])
            z=np.array(r['predictions'])
            assert abs(f1_score(y,z,average='weighted')-r['weighted_f1'])<1e-8
            scores.append(100*r['weighted_f1'])
            bank.append(z)
            rows.append(dict(dataset=ds,mode=mode,seed=s,epoch=epoch,wf1=scores[-1],acc=100*(z==y).mean()))
        pred[mode]=np.stack(bank)
        summary.append(dict(dataset=ds,mode=mode,seed0=scores[0],seed1=scores[1],seed42=scores[2],
                            wf1=statistics.mean(scores),sd=statistics.stdev(scores)))
    same=(pred['ce']==pred['ce'][0]).all(0)
    for name,m in [('agree',same),('disagree',~same)]:
        a,b=[pred[k][:,m]==y[m] for k in ('full','uniform')]
        groups.append(dict(dataset=ds,group=name,n=m.sum(),full_acc=a.mean()*100,uniform_acc=b.mean()*100,
                           full_fixes=(a&~b).sum(),full_breaks=(~a&b).sum()))
save('summary',summary)
save('peaks',rows)
save('groups',groups)
