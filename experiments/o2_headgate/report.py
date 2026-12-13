"""Compare matched folds only. Never use test-set selection."""
import csv,json
from pathlib import Path
from statistics import mean
from math import isfinite

root=Path('results/o2_headgate')
def read(p):
    return json.loads(p.read_text())

def save(name,rows):
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

runs={}
for fold in range(1,5):
    for seed in [0,1,42]:
        for mode in ['baseline','static','dynamic']:
            parent=root.parent/'o2_general' if mode=='baseline' else root
            p=parent/'runs'/f'{mode}-Ses0{fold}-iemocap_O2_seed{seed}'
            c=read(p/'config.json')
            t=c['training']
            assert t['selection']=='dev' and t['seed']==seed and t.pop('axis_mode')==mode
            assert t.pop('causal')==c['model'].pop('causal')==True
            assert c['parameter_count']==dict(baseline=2608258,static=2608260,dynamic=2608772)[mode]
            t.pop('output')
            train,dev=c['train_dialogue_ids'],c['dev_dialogue_ids']
            assert len(set(train+dev))==len(train+dev)==120
            assert all(d.startswith(f'Ses0{fold}') for d in dev)
            assert all(d[:5] in {f'Ses0{i}' for i in range(1,5) if i!=fold} for d in train)
            protocol=(train,dev,c['model'],t,c['pickle_sha256'])
            if mode=='baseline':
                ref=protocol
            assert protocol==ref
            history=read(p/'history.json')
            assert [r['epoch'] for r in history]==list(range(1,101))
            v=read(p/'verify.json')
            assert read(p/'status.json')['state']=='complete' and v['reloaded'] and v['mode']==mode
            x=[100*r['weighted_f1'] for r in history]
            assert all(isfinite(a) for a in x) and all(isfinite(r['train_loss']) for r in history)
            best=read(p/'best_dev_metrics.json')
            assert best['epoch']==x.index(max(x))+1 and max(x)==100*v['probe']['on'][0]
            runs[fold,seed,mode]=dict(fold=fold,seed=seed,mode=mode,epoch=best['epoch'],
                fixed=x[19],peak=max(x),near=mean(x[14:25]),tail=mean(x[-10:]),acc20=100*history[19]['accuracy'])
save('scores.csv',list(runs.values()))
for m in ('baseline','static','dynamic'):
    g=[r for r in runs.values() if r['mode']==m]
    print(m,{k:round(mean(r[k] for r in g),4) for k in list(g[0])[4:]})
for a,b in [('baseline','static'),('baseline','dynamic'),('static','dynamic')]:
    for metric in ['fixed','peak']:
        delta=[[runs[f,s,b][metric]-runs[f,s,a][metric] for s in (0,1,42)] for f in range(1,5)]
        print(a,b,metric,'folds',[round(mean(v),3) for v in delta],
              'seeds',[round(mean(v),3) for v in zip(*delta)],'wins',sum(v>0 for d in delta for v in d))
with (root/'groups.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==288
stats=[]
for point in ('fixed','best_dev'):
    for mode in ('static','dynamic'):
        for layer in ('1','2'):
            for slot in 'TAV':
                g=[r for r in rows if (r['point'],r['mode'],r['layer'],r['slot'])==(point,mode,layer,slot)]
                assert len(g)==12
                stats.append(dict(point=point,mode=mode,layer=layer,slot=slot,
                      **{k:mean(float(r[k]) for r in g) for k in ['mean','std','shift','same','auc']}))
                print(point,mode,layer,slot,*[round(i,5) for i in list(stats[-1].values())[4:]])
save('gain_summary.csv',stats)
for m in ('static','dynamic'):
    v=[read(p)['probe'] for p in sorted((root/'runs').glob(m+'-*/verify.json'))]
    print(m,'off-on',100*mean(r['off'][0]-r['on'][0] for r in v),'flips',sum(r['off'][1] for r in v))
with (root/'amplitude.csv').open() as f:
    probes=list(csv.DictReader(f))
assert len(probes)==144
for point in ('fixed','best_dev'):
    for factor in ('0','10','-10','50','-50'):
        r=[x for x in probes if x['point']==point and x['factor']==factor]
        assert len(r)==12
        print(point,factor,'flips',sum(int(x['flips']) for x in r),
              'delta,shift,same',*[round(mean(float(x[k]) for x in r),4) for k in ['delta','shift','same']])
with (root/'centered.csv').open() as f:
    centered=list(csv.DictReader(f))
assert len(centered)==120
for point in ('fixed','best_dev'):
    for factor in ('0','10','-10','50','-50'):
        r=[x for x in centered if x['point']==point and x['factor']==factor]
        assert len(r)==12
        print('centered',point,factor,*[round(mean(float(x[k]) for x in r),4) for k in ['delta','shift','same']],
              'wins',sum(float(x['delta'])>0 for x in r))
