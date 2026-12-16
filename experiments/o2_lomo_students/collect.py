"""Verify the archived and new student records. Only aggregate data leave biggpu."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

read=lambda p:json.loads(p.read_text())
weights=read(Path('weights.json'))
seeds=(0,1,42)
records=[]
summary=[]
for ds in ('iemocap','f4','f1','meldA','meldB'):
    name='meld' if ds.startswith('meld') else ds
    m3=ds.startswith('f')
    base=Path('..')/('O2_M3ED_20261213' if m3 else 'O2_KDHigh_20261213')/name
    scores={}
    for mode in ('mean','full','mass'):
        group=[]
        for seed in seeds:
            job=Path(f'{ds}_{mode}_{seed}')
            if mode!='mean':
                if not (job/'verified').exists():
                    continue
                meta=read(job/'job.json')['targets']
                assert meta['weights']==weights[ds] and meta['method']==mode
                assert meta['cache']==hashlib.sha256(Path(f'{ds}_{mode}.pt').read_bytes()).hexdigest()
            if m3:
                d=base/f'kd_{seed}' if mode=='mean' else job
                cfg=read((base if mode=='mean' else d)/'config.json')
                assert cfg['sha256']==read(base/'config.json')['sha256']
                r=read(d/'metrics.json')
                assert r['selection']=='val_wf1' and r['seed']==seed and len(r['val'])==50
                epoch=r['epoch']
                val=max(z['wf1'] for z in r['val'])
                assert val==r['val'][epoch-1]['wf1']
                test=r['test']
                wf,acc,classes=test['wf1'],test['acc'],test['class_f1']
                ck=d/'best.pt'
            else:
                d=(base/'T1_A1' if mode=='mean' else job)/'runs'/f'{name}_O2_seed{seed}'
                ref=read(base/'T1_A1'/'runs'/f'{name}_O2_seed{seed}'/'config.json')
                cfg=read(d/'config.json')
                for key in ('train_dialogue_ids','test_dialogue_ids','pickle_sha256','model'):
                    assert cfg[key]==ref[key]
                assert cfg['training']['seed']==seed and cfg['training']['kd_alpha']==1
                hist=read(d/'history.json')
                test=read(d/'best_test_metrics.json')
                epoch=test['epoch']
                val=None
                assert len(hist)==(100 if ds=='iemocap' else 50)
                assert max(x['weighted_f1'] for x in hist)==test['weighted_f1']==hist[epoch-1]['weighted_f1']
                wf,acc=100*test['weighted_f1'],100*test['accuracy']
                classes=[100*x for x in test['class_f1']]
                ck=d/'best_test.pt'
            group.append(wf)
            records.append(dict(dataset=ds,mode=mode,seed=seed,epoch=epoch,validation=val,wf1=wf,
                acc=acc,class_f1=classes,checkpoint=hashlib.sha256(ck.read_bytes()).hexdigest()))
        if len(group)==3:
            scores[mode]=group
            diff=[x-y for x,y in zip(group,scores['mean'])]
            row=dict(ds=ds,mode=mode,seed0=group[0],seed1=group[1],seed42=group[2],
                     wf1=mean(group),sd=stdev(group),delta=mean(diff),wins=sum(x>0 for x in diff))
            summary.append(row)
            print(ds,mode,*[round(v,3) for v in group],round(mean(group),3),round(stdev(group),3))
if len(records)==45:
    Path('records.json').write_text(json.dumps(records,indent=2)+'\n')
    with open('summary.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=summary[0],lineterminator='\n')
        w.writeheader()
        w.writerows(summary)
