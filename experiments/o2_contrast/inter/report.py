"""Extend the parent analysis with matched inter-only retraining."""
import csv,json
from pathlib import Path
from statistics import mean
from math import isfinite
root=Path('results/o2_contrast/inter')
def read(p):
    return json.loads(p.read_text())
def load(p):
    with p.open() as f:
        return list(csv.DictReader(f))
def save(name,rows):
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

rows=[]
prior=load(root.parent/'scores.csv')
for f in range(1,5):
    for s in (0,1,42):
        tag=f'Ses0{f}-iemocap_O2_seed{s}'
        p=root/'runs'/('inter-'+tag)
        c=read(p/'config.json')
        ref=read(root.parent/'runs'/('contrast-'+tag)/'config.json')
        assert c['parameter_count']==2641026
        for k in ('model','pickle_sha256','dev_dialogue_ids','train_dialogue_ids'):
            assert c[k]==ref[k]
        t=c['training']
        assert t==dict(ref['training'],axis_mode='inter',output=t['output'])
        assert t['selection']=='dev' and t['seed']==s and t['causal']
        h=read(p/'history.json')
        assert [r['epoch'] for r in h]==list(range(1,101))
        assert read(p/'status.json')['state']=='complete'
        x=[100*r['weighted_f1'] for r in h]
        assert all(isfinite(a) for a in x) and all(isfinite(r['train_loss']) for r in h)
        v=read(p/'verify.json')
        assert v['reloaded'] and v['probe']['on'][0]*100==max(x)
        assert read(p/'best_dev_metrics.json')['epoch']==x.index(max(x))+1
        rows.append(dict(fold=f,seed=s,mode='inter',epoch=x.index(max(x))+1,fixed=x[19],peak=max(x),
                         near=mean(x[14:25]),tail=mean(x[-10:]),acc20=h[19]['accuracy']*100))
save('scores.csv',rows)
print({k:mean(r[k] for r in rows) for k in list(rows[0])[4:]})
for m in ('baseline','contrast','context'):
    ref={(int(r['fold']),int(r['seed'])):r for r in prior if r['mode']==m}
    for metric in ('fixed','peak'):
        d=[r[metric]-float(ref[r['fold'],r['seed']][metric]) for r in rows]
        print(m,metric,round(mean(d),4),sum(v>0 for v in d),
              [round(mean(d[i:i+3]),4) for i in range(0,12,3)],
              [round(mean(d[i::3]),4) for i in range(3)])
groups=load(root/'groups.csv')
assert len(groups)==180
summary=[]
for pt in ('fixed','best_dev'):
    for m in (['context','contrast'] if pt=='fixed' else ['baseline','context','contrast']):
        for group,count in [('first',120),('shift',2572),('same',3118)]:
            g=[r for r in groups if (r['point'],r['ref'],r['group'])==(pt,m,group)]
            n,x,y,u,v=[sum(int(r[k]) for r in g) for k in ('n','orig','errors','fixed','broken')]
            assert len(g)==12 and n==3*count and x-y==u-v
            summary.append(dict(point=pt,ref=m,group=group,n=n,ref_err=round(100*x/n,3),
                            err=round(100*y/n,3),fixed=u,broken=v))
            print(*summary[-1].values())
save('summary.csv',summary)
abl=load(root/'ablation.csv')
assert len(abl)==24
for pt in ('fixed','best_dev'):
    g=[r for r in abl if r['point']==pt]
    print(pt,mean(float(r['delta']) for r in g),*[sum(int(r[k]) for r in g) for k in ('shift','same')])
