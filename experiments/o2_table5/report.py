"""Collect verified student results and compare against archived matched seeds."""
from pathlib import Path
from statistics import mean, stdev
import csv
import hashlib
import json

old=Path('../O2_LOMOStudents_20261216')
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
refs={(r['dataset'],r['seed']):r for r in read(Path('../O2_LOMOSix_20261216/records.json'))}
records=[]
summary=[]
for ds in ('iemocap','f4','meldB'):
    short='meld' if ds.startswith('meld') else ds
    for method in ('teacher','view','six'):
        prefix=ds
        items=[]
        original=read(old/f'{ds}_full.json')
        for seed in (0,1,42):
            d=Path(f'{prefix}_{method}_{seed}')
            if not (d/'verified').exists():
                continue
            job=read(d/'job.json')
            meta=job['targets']
            assert job['seed']==seed and meta==read(Path(f'{prefix}_{method}.json'))
            assert sha(Path(f'{prefix}_{method}.pt'))==meta['cache']
            assert meta['alpha']==meta['temperature']==1 and meta['method']==method
            if method=='six':
                assert meta['weights']==[1/6]*6
                assert list(meta['teachers'].values())[:3]==original['teachers']['tav']
                assert len(set(meta['teachers'].values()))==6
            else:
                assert meta['teachers']=={v:(h if v=='tav' else h[2]) for v,h in original['teachers'].items()}
                assert meta['weights']==([.5,1/6,1/6,1/6] if method=='teacher' else [.25]*4)
            ref=old/f'{ds}_full_{seed}'
            if ds.startswith('f'):
                cfg=read(d/'config.json')
                prior=read(ref/'config.json')
                for k in ('sha256','lr','dropout','batch_size','epochs','seed','selection','kd_weight'):
                    assert cfg[k]==prior[k]
                info=read(d/'metrics.json')
                assert len(info['val'])==50 and info['selection']=='val_wf1' and info['seed']==seed
                ep=info['epoch']
                val=max(t['wf1'] for t in info['val'])
                assert info['val'][ep-1]['wf1']==val
                wf,acc,cls=[info['test'][k] for k in ('wf1','acc','class_f1')]
                ck=d/'best.pt'
            else:
                sub=Path('runs')/f'{short}_O2_seed{seed}'
                cfg=read(d/sub/'config.json')
                prior=read(ref/sub/'config.json')
                for k in ('model','train_dialogue_ids','test_dialogue_ids','pickle_sha256'):
                    assert cfg[k]==prior[k]
                for k in ('kd_alpha','seed','lr','batch_size','epochs'):
                    assert cfg['training'][k]==prior['training'][k]
                hist=read(d/sub/'history.json')
                test=read(d/sub/'best_test_metrics.json')
                ep=test['epoch']
                val=None
                assert len(hist)==cfg['training']['epochs']
                assert max(t['weighted_f1'] for t in hist)==hist[ep-1]['weighted_f1']==test['weighted_f1']
                wf,acc,cls=100*test['weighted_f1'],100*test['accuracy'],[100*v for v in test['class_f1']]
                ck=d/sub/'best_test.pt'
            row=dict(dataset=ds,mode=method,job=d.name,seed=seed,epoch=ep,val=val,wf1=wf,
                     acc=acc,class_f1=cls,checkpoint=sha(ck),target=meta['cache'])
            items.append(wf)
            if prefix==ds:
                records.append(row)
        if len(items)==3:
            row=dict(dataset=ds,method=method,seed0=items[0],seed1=items[1],seed42=items[2],wf1=mean(items),sd=stdev(items))
            diff=[refs[ds,s]['wf1']-wf for s,wf in zip((0,1,42),items)]
            row['fitted_minus_control']=mean(diff)
            row['fitted_wins']=sum(x>0 for x in diff)
            summary.append(row)
            print(ds,method,*[round(x,3) for x in items],round(mean(items),3),round(stdev(items),3))
if len(records)==24 and len(summary)==8:
    assert len({r['job'] for r in records})==24
    Path('records.json').write_text(json.dumps(records,indent=2)+'\n')
    with open('summary.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=summary[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(summary)
