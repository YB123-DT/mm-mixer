"""Validate all matched runs, summarize KD and PGM effects."""
from pathlib import Path
from statistics import mean
from math import isfinite
import csv,json

root=Path('results/o2_csskd')
def read(p):
    return json.loads(p.read_text())
def save(name,rows):
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

modes=['baseline']+read(Path(__file__).with_name('plan.json'))
seeds=[0,1,42]
rows={}
for f in range(1,5):
    for s in seeds:
        for m in modes:
            parent=root.parent/'o2_general' if m=='baseline' else root
            p=parent/'runs'/f'{m}-Ses0{f}-iemocap_O2_seed{s}'
            c=read(p/'config.json')
            t=c['training']
            assert t.pop('axis_mode')==m and t['seed']==s and t['selection']=='dev'
            t.pop('output')
            assert c['model']['causal'] and t['causal']
            assert c['parameter_count']==2608258+4626*(m!='baseline')
            train,dev=c['train_dialogue_ids'],c['dev_dialogue_ids']
            assert len(set(train+dev))==len(train+dev)==120
            assert all(d.startswith(f'Ses0{f}') for d in dev)
            assert all(d[:5] in {f'Ses0{i}' for i in range(1,5) if i!=f} for d in train)
            protocol=(train,dev,c['model'],t,c['pickle_sha256'])
            if m=='baseline':
                ref=protocol
            else:
                assert protocol==ref
                kd=c['distillation']
                assert kd['mode']==m and kd['temperature']==1 and not kd['teacher_detach']
                assert kd['pgm']==(m in ('pgm','weighted')) and kd['class_weight']==(m=='weighted')
            h=read(p/'history.json')
            assert [r['epoch'] for r in h]==list(range(1,101))
            v=read(p/'verify.json')
            assert read(p/'status.json')['state']=='complete' and v['reloaded'] and v['mode']==m
            x=[100*r['weighted_f1'] for r in h]
            assert all(isfinite(a) for a in x) and all(isfinite(r['train_loss']) for r in h)
            best=read(p/'best_dev_metrics.json')
            assert best['epoch']==x.index(max(x))+1 and max(x)==100*v['probe']['on'][0]
            weights=[w for r in h for w in r.get('kd_weights',[[1,0,0]])]
            assert all(abs(sum(w)-1)<1e-5 and min(w)>=0 for w in weights)
            rows[f,s,m]=dict(fold=f,seed=s,mode=m,epoch=best['epoch'],fixed=x[19],peak=max(x),
                near=mean(x[14:25]),tail=mean(x[-10:]),acc20=100*h[19]['accuracy'],macro20=100*h[19]['macro_f1'],
                **dict(zip(('main','aux','kl'),map(mean,zip(*weights)))),
                **{k:100*v for k,v in zip(c['classes'],h[19]['class_f1'])})
save('scores.csv',list(rows.values()))
for m in modes:
    g=[r for r in rows.values() if r['mode']==m]
    print(m,{k:round(mean(r[k] for r in g),4) for k in list(g[0])[4:]})
paired=[]
for a,b in [('baseline',m) for m in modes[1:]]+list(zip(modes[1:],modes[2:])):
    for metric in ['fixed','peak']:
        delta=[[rows[f,s,b][metric]-rows[f,s,a][metric] for s in seeds] for f in range(1,5)]
        paired.append(dict(ref=a,mode=b,metric=metric,delta=mean(map(mean,delta)),
            wins=sum(v>0 for d in delta for v in d),**{f'fold{i+1}':mean(d) for i,d in enumerate(delta)},
            **{f'seed{s}':mean(d) for s,d in zip(seeds,zip(*delta))}))
        print(a,b,metric,*[round(v,4) for v in list(paired[-1].values())[3:]])
save('paired.csv',paired)
advance=[m for m in modes[1:] if all(r['delta']>0 and (r['metric']=='peak' or
    sum(r[f'fold{i}']>0 for i in range(1,5))>=3) for r in paired if r['ref']=='baseline' and r['mode']==m)]
print('advance',advance)
(root/'advance.json').write_text(json.dumps(advance)+'\n')
with (root/'groups.csv').open() as f:
    records=list(csv.DictReader(f))
assert len(records)==360
groups=[]
for point,a,b,g in sorted(set((r['point'],r['ref'],r['mode'],r['group']) for r in records)):
    part=[r for r in records if (r['point'],r['ref'],r['mode'],r['group'])==(point,a,b,g)]
    n,old,new,u,v=[sum(int(r[k]) for r in part) for k in ('n','orig','errors','fixed','broken')]
    assert len(part)==12 and old-new==u-v and n==dict(first=360,shift=7716,same=9354)[g]
    groups.append(dict(point=point,ref=a,mode=b,group=g,n=n,err_before=100*old/n,err_after=100*new/n,fixed=u,broken=v))
save('group_summary.csv',groups)
