"""Run in the experiment directory after verification. No predictions exported."""
from pathlib import Path
import csv
import json
import statistics
import numpy as np
from sklearn.metrics import f1_score


def read(path):
    return json.loads(path.read_text())


def write(name, records):
    with open(name+'.csv','w') as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(records)


rows,groups,summary = [],[],[]
for ds in ('iemocap','meld'):
    root=Path(ds)
    control=Path('../O2_KDGrid_20261213') if ds=='iemocap' else root
    paths={'B0':root/'base','B1':root/'T1_A1/runs','fixed':control/'T1_A0.5/runs'}
    predictions={}
    for mode in ('B0','B1','fixed','B2','B3','B4'):
        preds=[]
        wf=[]
        for seed in (0,1,42):
            d=paths[mode]/f'{ds}_O2_seed{seed}' if mode in paths else Path(f'{ds}_{mode}_{seed}')
            if mode not in paths:
                assert Path(str(d)+'.verified').exists()
            cfg=read(d/'config.json')
            if mode=='B0' and seed==0:
                base=cfg
            assert all(cfg[k]==base[k] for k in ['model','test_dialogue_ids','train_dialogue_ids','classes','pickle_sha256'])
            if mode in ('fixed','B1'):
                meta=cfg['training']['kd_meta']
                assert meta['temperature']==1 and meta['alpha']==(.5 if mode=='fixed' else 1.)
            ref=read(d/'best_test_predictions.json')
            if mode=='B0' and seed==0:
                y=np.array(ref['labels'])
            assert np.array_equal(y,ref['labels'])
            pred=np.array(ref['predictions'])
            preds.append(pred)
            best=read(d/'best_test_metrics.json')
            hist=read(d/'history.json')
            assert len(hist)==(100 if ds=='iemocap' else 50)
            assert best['weighted_f1']==max(r['weighted_f1'] for r in hist)
            assert abs(f1_score(y,pred,average='weighted')-best['weighted_f1'])<1e-8
            wf.append(100*best['weighted_f1'])
            beta=''
            if mode not in paths:
                lines=(d/'precision.log').read_text().splitlines()
                assert len(lines)==len(hist)
                beta=lines[best['epoch']-1]
                assert all(float(x)>0 and np.isfinite(float(x)) for x in beta.split())
            rows.append(dict(ds=ds,mode=mode,seed=seed,epoch=best['epoch'],wf1=wf[-1],
                             acc=100*best['accuracy'],beta_means_min_max=beta))
        predictions[mode]=np.stack(preds)
        if mode=='B0':
            votes=(predictions[mode]==y).sum(0)
        summary.append(dict(ds=ds,mode=mode,mean=statistics.mean(wf),sd=statistics.stdev(wf),seed0=wf[0],seed1=wf[1],seed42=wf[2]))
    for mode,p in predictions.items():
        for count in range(4):
            mask=votes==count
            a=predictions['B1'][:,mask]==y[mask]
            b=p[:,mask]==y[mask]
            groups.append(dict(ds=ds,mode=mode,votes=count,n=mask.sum(),acc=100*b.mean(),
                               fixed_vs_B1=(b&~a).sum(),broken_vs_B1=(a&~b).sum(),net=b.sum()-a.sum()))
write('peaks',rows)
write('votes',groups)
write('summary',summary)
