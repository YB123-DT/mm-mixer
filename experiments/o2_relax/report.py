import csv
import json
import statistics as st
from pathlib import Path

root=Path('results/o2_relax')
seeds=(0,1,42,43,44,45)
policies=('P1','R02','R10','R30')


def read(path):
    return json.loads(path.read_text())


def save(name,rows):
    with (root/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


rows=[]
for seed in seeds:
    ref=root.parent/'o2_spectral/runs'/f'{seed}-P1-3-5'
    original=read(ref/'config.json')
    hist=read(ref/'history.json')
    for policy in policies:
        p=ref if policy=='P1' else root/'runs'/f'{seed}-{policy}-3-5'
        if not (p/'verify.json').exists():
            continue
        c=read(p/'config.json')
        assert c['parameter_count']==(2608246 if policy=='P1' else 2608258)
        assert c['training']==dict(original['training'],policy=policy,output=c['training']['output'])
        for key in ('model','train_dialogue_ids','test_dialogue_ids','pickle_sha256'):
            assert c[key]==original[key]
        h=read(p/'history.json')
        assert len(h)==100 and read(p/'status.json')['state']=='complete'
        assert all(x[k]==y[k] for x,y in zip(h,hist) for k in ('epoch','order_hash','learning_rate'))
        v=read(p/'verify.json')
        assert v['reloaded'] and v['n']==1623
        best=max(h,key=lambda r:r['weighted_f1'])
        b=read(p/'best_test_metrics.json')
        assert all(b[k]==best[k] for k in ('epoch','weighted_f1','accuracy'))
        geo=read(p/'geometry.json') if policy!='P1' else []
        rows.append(dict(seed=seed,policy=policy,peak=100*b['weighted_f1'],epoch=b['epoch'],
                         delta=100*(b['weighted_f1']-max(t['weighted_f1'] for t in hist)),
                         window=100*st.mean(r['weighted_f1'] for r in h[19:30]),
                         acc=100*b['accuracy'],macro=100*b['macro_f1'],
                         max_deviation=100*max((a['max_abs'] for a in geo),default=0)))
save('scores.csv',rows)
summary=[]
for policy in policies:
    g=[r for r in rows if r['policy']==policy]
    x=[r['peak'] for r in g]
    print(policy,[round(v,3) for v in x])
    if len(g)==6:
        summary.append(dict(policy=policy,mean=st.mean(x),sd=st.stdev(x),wins=sum(r['delta']>0 for r in g),
                            **{k:st.mean(r[k] for r in g) for k in ('delta','window','acc','macro','max_deviation')}))
        print(summary[-1])
save('summary.csv',summary)
