"""Report peaks against archived hard, pure, and uniform targets."""
from pathlib import Path
import csv
import json
import statistics
import sys
import numpy as np
from sklearn.metrics import f1_score


def read(path):
    return json.loads(path.read_text())


def write(name,rows):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


peaks,summary,groups=[],[],[]
for ds in (sys.argv[1:] or ['iemocap','meld']):
    base=Path('../O2_KDHigh_20261213',ds)
    old=[base/'base',base/'T1_A1/runs',Path('../O2_KDUniform_20261214',ds,'runs')]
    ref=read(old[0]/f'{ds}_O2_seed0/config.json')
    meta=read(base/'T1_A1'/(ds+'.json'))
    split=read(Path(ds+'.groups.json'))
    y=np.array(split['labels'])
    common=np.array(split['common'])
    assert len(common)==len(y)
    preds={}
    for i in range(6):
        mode=f'K{i}'
        bank=[]
        scores=[]
        for s in (0,1,42):
            job=Path(f'{ds}_{mode}_{s}')
            root=old[i] if i<3 else job/'runs'
            d=root/f'{ds}_O2_seed{s}'
            cfg=read(d/'config.json')
            assert all(cfg[k]==ref[k] for k in ('model','classes','train_dialogue_ids','test_dialogue_ids','pickle_sha256','parameter_count'))
            args=cfg['training']
            assert args['seed']==s
            assert all(args[k]==ref['training'][k] for k in ('lr','lr_scheduler','batch_size','epochs','weight_decay'))
            if i:
                info=args['kd_meta']
                assert args['kd_alpha']==info['temperature']==1 and info['teachers']==meta['teachers']
                assert info.get('source_cache',info['cache'])==meta['cache']
            if i>=3:
                assert (job/'verified').exists() and info==read(job/(ds+'.json')) and info['method']==mode
            r=read(d/'best_test_predictions.json')
            hist=read(d/'history.json')
            epoch=read(d/'best_test_metrics.json')['epoch']
            assert len(hist)==args['epochs'] and np.array_equal(y,r['labels'])
            assert max(t['weighted_f1'] for t in hist)==hist[epoch-1]['weighted_f1']==r['weighted_f1']
            z=np.array(r['predictions'])
            assert abs(f1_score(y,z,average='weighted')-r['weighted_f1'])<1e-8
            scores.append(100*r['weighted_f1'])
            bank.append(z==y)
            peaks.append(dict(dataset=ds,mode=mode,seed=s,epoch=epoch,wf1=scores[-1],acc=100*(z==y).mean(),
                              match_top_other=info['match_top_other'] if i>=3 else '',tv=info['tv'] if i>=3 else ''))
        preds[mode]=np.stack(bank)
        summary.append(dict(dataset=ds,mode=mode,seed0=scores[0],seed1=scores[1],seed42=scores[2],
                            mean=statistics.mean(scores),sd=statistics.stdev(scores)))
    for group,mask in [('common',common),('different',~common)]:
        groups.append(dict(dataset=ds,group=group,n=mask.sum(),**{k:100*v[:,mask].mean() for k,v in preds.items()}))
write('peaks',peaks)
write('summary',summary)
write('groups',groups)
