"""Rebuild MELD grid and paired comparisons, excluding unfinished runs."""
from pathlib import Path
import csv
import json
import math
from statistics import mean, stdev

root=Path('results/o2_meld_tune')
previous=root.parent/'o2_spectral_meld'
screen=(0,1,42)
confirm=(43,44,45)
default=(625,4)


def read(p):
    return json.loads(p.read_text())


def save(name,rows):
    with (root/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def audit(p,seed,policy,l,d):
    ref=previous/'runs'/f'{seed}-P1'
    c=read(p/'config.json')
    old=read(ref/'config.json')
    assert c['model']==dict(old['model'],dropout=d/10)
    a=c['training']
    assert a==dict(old['training'],policy=policy,lr=l/1e7,dropout=d/10,output=a['output'])
    for k in ('train_dialogue_ids','test_dialogue_ids','pickle_sha256','classes','train_class_counts'):
        assert c[k]==old[k]
    assert c['parameter_count']==2278271-12*(policy=='P1')
    v=read(p/'verify.json')
    assert v['n']==2610 and v['reloaded'] and read(p/'status.json')['state']=='complete'
    h=read(p/'history.json')
    assert len(h)==50
    for i,(r,o) in enumerate(zip(h,read(ref/'history.json'))):
        assert r['epoch']==i+1 and r['order_hash']==o['order_hash']
        assert math.isclose(r['learning_rate'],l/2e7*(1+math.cos(math.pi*i/50)))
    b=read(p/'best_test_metrics.json')
    peak=max(h,key=lambda r:r['weighted_f1'])
    assert all(b[k]==peak[k] for k in ('epoch','weighted_f1','accuracy','macro_f1','class_f1'))
    return dict(policy=policy,lr=l/1e7,dropout=d/10,seed=seed,epoch=b['epoch'],
                wf1=100*b['weighted_f1'],acc=100*b['accuracy'],macro=100*b['macro_f1'],
                window10_20=mean(r['weighted_f1'] for r in h[9:20])*100,
                **dict(zip(c['classes'],[100*x for x in b['class_f1']])))


data={}
for s in screen+confirm:
    data['P1',*default,s]=audit(previous/'runs'/f'{s}-P1',s,'P1',*default)
for p in sorted((root/'runs').glob('*/verify.json')):
    s,m,l,d=p.parent.name.split('-')
    data[m,int(l),int(d),int(s)]=audit(p.parent,int(s),m,int(l),int(d))
save('scores.csv',list(data.values()))
summary=[]
for m,l,d in sorted({key[:3] for key in data}):
    for seeds in (screen,confirm,screen+confirm):
        if not all((m,l,d,s) in data for s in seeds):
            continue
        rows=[data[m,l,d,s] for s in seeds]
        values=[r['wf1'] for r in rows]
        summary.append(dict(policy=m,lr=l/1e7,dropout=d/10,seeds='/'.join(map(str,seeds)),sd=stdev(values),
                            **{k:mean(r[k] for r in rows) for k in list(rows[0])[5:]}))
        print(m,l,d,seeds[0],len(seeds),*(round(x,3) for x in values),'mean',round(mean(values),3),
              'sd',round(stdev(values),3))
save('summary.csv',summary)
if (root/'final.json').exists():
    selected=read(root/'final.json')
    grid=[r for r in summary if r['policy']=='P1' and r['seeds']=='0/1/42']
    assert len(grid)==15
    best=max(grid,key=lambda r:r['wf1'])
    assert (best['lr'],best['dropout'])==(selected['chosen'][0]/1e7,selected['chosen'][1]/10)
    assert math.isclose(best['wf1'],selected['mean']*100)
