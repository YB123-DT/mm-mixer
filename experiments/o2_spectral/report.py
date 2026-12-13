"""Audit paired Ses05 runs, including reused P0 checkpoints."""
from pathlib import Path
import csv
import json
import math
import statistics as st

root=Path('results/o2_spectral')
counts={'P0':2608258,'P1':2608246,'P2':2608258,'P3':2612866}


def read(p):
    return json.loads(p.read_text())


def save(name,rows):
    with (root/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


ref=read(root.parent/'o2_kdtune/runs/baseline-0-3-5-1-100/config.json')
orders={}
data={}
for path in sorted((root/'runs').glob('*/verify.json')):
    p=path.parent
    seed,m,l,d=p.name.split('-')
    seed=int(seed)
    lr=int(l)/10000
    drop=int(d)/10
    c=read(p/'config.json')
    assert c['model']==dict(ref['model'],dropout=drop)
    for k in ('train_dialogue_ids','test_dialogue_ids','pickle_sha256'):
        assert c[k]==ref[k]
    a=c['training']
    assert a.get('policy','P0')==m and c['parameter_count']==counts[m]
    assert all(a[k]==v for k,v in dict(ref['training'],seed=seed,lr=lr,dropout=drop,output=a['output']).items())
    v=read(path)
    assert v['n']==1623 and v['reloaded'] and read(p/'status.json')['state']=='complete'
    h=read(p/'history.json')
    assert len(h)==100
    if 'order_hash' in h[0]:
        trace=[x['order_hash'] for x in h]
        assert trace==orders.setdefault(seed,trace)
    for i,r in enumerate(h):
        assert r['epoch']==i+1 and math.isfinite(r['train_loss'])
        assert math.isclose(r['learning_rate'],lr*(1+math.cos(i*math.pi/100))/2)
    b=max(h,key=lambda r:r['weighted_f1'])
    best=read(p/'best_test_metrics.json')
    assert all(b[k]==best[k] for k in ('epoch','weighted_f1','accuracy','class_f1'))
    data[m,lr,drop,seed]=dict(policy=m,lr=lr,dropout=drop,seed=seed,epoch=b['epoch'],
        peak=b['weighted_f1']*100,acc=b['accuracy']*100,macro=b['macro_f1']*100,
        window=100*st.mean(x['weighted_f1'] for x in h[19:30]),reused=(p/'reuse.json').exists())
print('verified',len(data))
save('scores.csv',list(data.values()))
summary=[]
for m,l,d in sorted({k[:3] for k in data}):
    for seeds in ((0,1,42),(43,44,45),(0,1,42,43,44,45)):
        if not all((m,l,d,s) in data for s in seeds):
            continue
        rows=[data[m,l,d,s] for s in seeds]
        x=[r['peak'] for r in rows]
        summary.append(dict(policy=m,lr=l,dropout=d,seeds='/'.join(map(str,seeds)),
                            mean=st.mean(x),sd=st.stdev(x),window=st.mean(r['window'] for r in rows),
                            acc=st.mean(r['acc'] for r in rows),macro=st.mean(r['macro'] for r in rows)))
        print(m,l,d,summary[-1]['seeds'],*(round(v,3) for v in x),'avg',round(st.mean(x),3),
              round(st.stdev(x),3),'window',round(summary[-1]['window'],3))
save('summary.csv',summary)
if (root/'final.json').exists():
    for m,(l,d) in read(root/'final.json').items():
        g=[r for r in summary if r['policy']==m and r['seeds']=='0/1/42']
        assert len(g)==6
        best=max(g,key=lambda r:r['mean'])
        assert (l/10000,d/10)==(best['lr'],best['dropout'])
