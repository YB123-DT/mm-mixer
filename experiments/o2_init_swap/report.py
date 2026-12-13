"""Paired initial parameter transplants at fixed recipient order and dropout."""
import csv
import json
import statistics as st
from pathlib import Path

root = Path('results/o2_init_swap')
sizes = [0,755456,18,131072,656898,1051136,4614]


def read(p):
    return json.loads(p.read_text())


def save(name, rows):
    if rows:
        with (root/name).open('w') as f:
            out = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
            out.writeheader()
            out.writerows(rows)


def metrics(h):
    return (max(r['weighted_f1'] for r in h)*100,
            st.mean(r['weighted_f1'] for r in h[19:30])*100)


rows = []
paths = [root,root.parent/'o2_init_policy']
for p in sorted(p for base in paths for p in base.glob('runs/*')):
    if not (p/'verify.json').exists():
        continue
    s,d,i = map(int,p.name.split('-'))
    ref = root.parent/'o2_seed_split/runs'/f'{s}-{s}-{s}-3'
    old = read(ref/'config.json')
    cfg = read(p/'config.json')
    for k in ('model','train_dialogue_ids','test_dialogue_ids','pickle_sha256','parameter_count'):
        assert cfg[k]==old[k]
    a = cfg['training']
    assert a['seed']==s and a['donor']==d and a['part']==i
    assert sum(a['transplanted'].values())==(sizes[i] if i<7 else 18)
    assert all(v==a[k] for k,v in old['training'].items()
               if k not in ('ema_decay','order_seed','dropout_seed','output'))
    h = read(p/'history.json')
    b = read(ref/'history.json')
    assert len(h)==len(b)==100
    for x,y in zip(h,b):
        for k in ('epoch','order_hash','learning_rate'):
            assert x[k]==y[k]
        if not i:
            assert x['weighted_f1']==y['weighted_f1']
    audit = read(p/'verify.json')
    assert audit['n']==1623 and audit['reloaded'] and read(p/'status.json')['state']=='complete'
    peak,window = metrics(h)
    base,early = metrics(b)
    best = read(p/'best_test_metrics.json')
    assert peak==100*best['weighted_f1']
    rows.append(dict(part=i,recipient=s,donor=d,epoch=best['epoch'],peak=peak,window=window,
                     delta=peak-base,window_delta=window-early))
save('scores.csv',rows)
print(len(rows),'verified')
summary = []
for i in range(1,7):
    g = [r for r in rows if r['part']==i]
    if len(g)!=6:
        continue
    result = dict(part=i)
    for k in ('delta','window_delta'):
        result[k+'_abs']=st.mean(abs(r[k]) for r in g)
        result[k+'_from0']=st.mean(r[k] for r in g if r['donor']==0)
        result[k+'_replace0']=st.mean(r[k] for r in g if r['recipient']==0)
    print(i,*(round(v,3) for v in list(result.values())[1:]))
    summary.append(result)
save('summary.csv',summary)
policies = []
for i in (0,7,8,9,10):
    g = sorted((r for r in rows if r['part']==i), key=lambda r:r['recipient'])
    if len(g)!=3:
        continue
    vals = [r['peak'] for r in g]
    assert [r['recipient'] for r in g]==[0,1,42]
    policies.append(dict(part=i,seed0=vals[0],seed1=vals[1],seed42=vals[2],
                         mean=st.mean(vals),sd=st.stdev(vals),window=st.mean(r['window'] for r in g)))
    print('policy',i,*(round(x,3) for x in list(policies[-1].values())[1:]))
save('policies.csv',policies)

extra = root.parent/'o2_init_confirm/runs'
pairs = []
for seed in (43,44,45):
    for part in (0,10):
        p = extra/f'{seed}-{seed}-{part}'
        if not (p/'verify.json').exists():
            continue
        ref = read(root/'runs/0-0-0/config.json')
        c = read(p/'config.json')
        for key in ('model','train_dialogue_ids','test_dialogue_ids','pickle_sha256','parameter_count'):
            assert c[key]==ref[key]
        a = c['training']
        assert sum(a['transplanted'].values())==(18 if part else 0)
        assert a==dict(ref['training'],output=a['output'],seed=seed,donor=seed,
                       part=part,transplanted=a['transplanted'])
        h = read(p/'history.json')
        assert len(h)==100 and read(p/'status.json')['state']=='complete'
        audit = read(p/'verify.json')
        assert audit['n']==1623 and audit['reloaded']
        trace = [(r['epoch'],r['learning_rate'],r['order_hash']) for r in h]
        if part==0:
            original = trace
        else:
            assert trace==original
        peak,window = metrics(h)
        assert peak==100*read(p/'best_test_metrics.json')['weighted_f1']
        pairs.append(dict(part=part,seed=seed,peak=peak,window=window))
if len(pairs)==6:
    save('confirmation.csv',pairs)
    for part in (0,10):
        new = [x['peak'] for x in pairs if x['part']==part]
        all_s = new+[x['peak'] for x in rows if x['part']==part]
        for x in (new,all_s):
            print(part,x,st.mean(x),st.stdev(x))
