"""Compare matched folds only. Never use test-set selection."""
import csv,json
from pathlib import Path
from statistics import mean
from math import isfinite

root=Path('results/o2_direction')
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
        for mode in ['baseline','bi','split']:
            parent=root.parent/'o2_general' if mode=='baseline' else root
            p=parent/'runs'/f'{mode}-Ses0{fold}-iemocap_O2_seed{seed}'
            c=read(p/'config.json')
            t=c['training']
            assert t['selection']=='dev' and t['seed']==seed and t.pop('axis_mode')==mode
            assert t.pop('causal')==c['model'].pop('causal')==(mode=='baseline')
            assert c['parameter_count']==2608258+1028*(mode=='split')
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
for m in ('baseline','bi','split'):
    g=[r for r in runs.values() if r['mode']==m]
    print(m,{k:round(mean(r[k] for r in g),4) for k in list(g[0])[4:]})
for a,b in [('baseline','bi'),('baseline','split'),('bi','split')]:
    for metric in ['fixed','peak']:
        delta=[[runs[f,s,b][metric]-runs[f,s,a][metric] for s in (0,1,42)] for f in range(1,5)]
        print(a,b,metric,'folds',[round(mean(v),3) for v in delta],
              'seeds',[round(mean(v),3) for v in zip(*delta)],'wins',sum(v>0 for d in delta for v in d))
with (root/'groups.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==144
summary=[]
for point,a,b in [('best_dev','baseline','bi'),('best_dev','baseline','split'),('best_dev','bi','split'),('fixed','bi','split')]:
    for group,count in [('first',120),('shift',2572),('same',3118)]:
        g=[r for r in rows if (r['point'],r['ref'],r['mode'],r['group'])==(point,a,b,group)]
        n,x,y,u,v=[sum(int(r[k]) for r in g) for k in ('n','orig','errors','fixed','broken')]
        assert len(g)==12 and n==3*count and x-y==u-v
        summary.append(dict(point=point,ref=a,mode=b,group=group,n=n,ref_err=round(100*x/n,3),
                            err=round(100*y/n,3),fixed=u,broken=v))
        print(*summary[-1].values())
save('summary.csv',summary)

confirm=[]
for seed in (0,1,42):
    base=root.parent/'dialogue_css_block_order_20261211/runs'/f'iemocap_O2_seed{seed}'
    ref=read(base/'config.json')
    for m in ('baseline','bi','split'):
        p=base if m=='baseline' else root/'confirm/runs'/f'{m}-Ses05-iemocap_O2_seed{seed}'
        c=read(p/'config.json')
        h=read(p/'history.json')
        for k in ('train_dialogue_ids','test_dialogue_ids','pickle_sha256'):
            assert c[k]==ref[k]
        assert c['model']==dict(ref['model'],causal=m=='baseline')
        assert [r['learning_rate'] for r in h[:20]]==[r['learning_rate'] for r in read(base/'history.json')[:20]]
        if m!='baseline':
            assert c['training']['selection']=='fixed20' and len(h)==20
            assert all('weighted_f1' not in r for r in h[:-1])
            assert read(p/'verify.json')['reloaded'] and read(p/'status.json')['epoch']==20
        confirm.append(dict(seed=seed,mode=m,epoch=20,**{k:100*h[19][k] for k in ('weighted_f1','accuracy','macro_f1')}))
save('confirm/scores.csv',confirm)
for m in ('baseline','bi','split'):
    x=[r['weighted_f1'] for r in confirm if r['mode']==m]
    print(m,x,mean(x))
