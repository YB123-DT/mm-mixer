"""Compare only the four held-out training sessions. No test scores are read."""
import csv,json,itertools,sys
from pathlib import Path
import numpy as np

root=Path('results/o2_general')
def read(p):
    return json.loads(p.read_text())
def write(name,rows):
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

modes=read(Path(__file__).with_name('plan.json'))
seeds=(0,1,42)
folds=(1,2,3,4)
ref=read(root.parent/'dialogue_css_block_order_20261211/runs/iemocap_O2_seed0/config.json')
ids=ref['train_dialogue_ids']
assert len(set(ids))==120 and set(ids).isdisjoint(ref['test_dialogue_ids'])
rows={}
for f,s,m in itertools.product(folds,seeds,modes):
    session=f'Ses0{f}'
    p=root/'runs'/f'{m}-{session}-iemocap_O2_seed{s}'
    if not (p/'verify.json').exists():
        continue
    c=read(p/'config.json')
    t=c['training']
    assert 'test_dialogue_ids' not in c and t['selection']=='dev' and 'test_ids' not in t
    assert t['seed']==s and t['axis_mode']==m and c['model']==ref['model']
    assert c['pickle_sha256']==ref['pickle_sha256']
    for k,v in ref['training'].items():
        if k not in ('train_ids','test_ids','selection','output','seed'):
            assert t[k]==v,k
    assert t['dev_ids']==c['dev_dialogue_ids']==[x for x in ids if x.startswith(session)]
    assert t['train_ids']==c['train_dialogue_ids']==[x for x in ids if not x.startswith(session)]
    h=read(p/'history.json')
    v=read(p/'verify.json')
    assert read(p/'status.json')['state']=='complete' and v['reloaded'] and v['mode']==m
    assert [r['epoch'] for r in h]==list(range(1,101))
    x=np.array([r['weighted_f1']*100 for r in h])
    losses=np.array([r['train_loss'] for r in h])
    assert np.isfinite(x).all() and np.isfinite(losses).all()
    best=read(p/'best_dev_metrics.json')
    assert best['epoch']==x.argmax()+1 and best['selection']=='strict_peak_dev_wf1'
    assert v['probe']['on'][0]*100==x.max()
    off,flips=v['probe'].get('all',v['probe']['on'])
    row=dict(session=f,seed=s,mode=m,n=v['n'],epoch=best['epoch'],peak=x.max(),fixed=x[19],
             near=x[14:25].mean(),macro20=100*h[19]['macro_f1'],acc20=100*h[19]['accuracy'],
             tail=x[-10:].mean(),loss20=losses[19],loss100=losses[-1],
             off_delta=100*off-x.max(),flips=flips,selection_delta=100*v['probe']['selection'][0]-x.max() if m=='tokens' else '')
    rows[f,s,m]=row

print(len(rows),'verified')
summ=[]
for m in modes[1:]:
    for ctrl in (['baseline'] if m=='shuffle' else ['baseline','shuffle']):
        for f in folds:
            if not all((f,s,a) in rows for s in seeds for a in (m,ctrl)):
                continue
            r=dict(mode=m,control=ctrl,session=f)
            for k in ('fixed','peak','near','tail','macro20','acc20','loss20','loss100'):
                r[k]=np.mean([rows[f,s,m][k]-rows[f,s,ctrl][k] for s in seeds])
            summ.append(r)
            print(m,ctrl,f,round(r['fixed'],3),round(r['peak'],3))
if '--progress' in sys.argv:
    sys.exit()
assert len(rows)==48 and len(summ)==20
for m,s in itertools.product(modes,seeds):
    assert sum(rows[f,s,m]['n'] for f in folds)==5810
write('scores.csv',list(rows.values()))
write('paired.csv',summ)
decisions={}
for m in modes:
    g=[r for r in rows.values() if r['mode']==m]
    print(m,{k:round(float(np.mean([r[k] for r in g])),4) for k in ('fixed','peak','near','tail','loss20','loss100','off_delta')})
    if m=='baseline':
        continue
    a=[r for r in summ if r['mode']==m and r['control']=='baseline']
    wins=sum(int(r['fixed']>0) for r in a)
    fixed=float(np.mean([r['fixed'] for r in a]))
    peak=float(np.mean([r['peak'] for r in a]))
    decisions[m]=dict(fixed_delta=fixed,peak_delta=peak,wins=wins,advance=bool(wins>=3 and fixed>0 and peak>0))
print(decisions)
(root/'decision.json').write_text(json.dumps(decisions,indent=2)+'\n')

classrows=[]
for m in modes:
    for s,f in itertools.product(seeds,folds):
        h=read(root/'runs'/f'{m}-Ses0{f}-iemocap_O2_seed{s}'/'history.json')
        classrows.append(dict(mode=m,seed=s,session=f,**{k:100*x for k,x in zip(ref['classes'],h[19]['class_f1'])}))
write('class20.csv',classrows)
for m in modes[1:]:
    table=lambda mode:np.array([[r[k] for k in ref['classes']] for r in classrows if r['mode']==mode]).reshape(3,4,6)
    diff=table(m)-table('baseline')
    print(m,ref['classes'],diff.mean((0,1)).round(3),'wins',(diff.mean(0)>0).sum(0))

# Per-session trajectories are descriptive and do not change the promotion rule.
curve=[]
for f in folds:
    for m in modes:
        histories=[read(root/'runs'/f'{m}-Ses0{f}-iemocap_O2_seed{s}'/'history.json') for s in seeds]
        for e in (5,10,15,20,25,30,40,50,75,100):
            curve.append(dict(session=f,mode=m,epoch=e,
                loss=np.mean([h[e-1]['train_loss'] for h in histories]),
                wf1=100*np.mean([h[e-1]['weighted_f1'] for h in histories])))
write('curve.csv',curve)

for m in modes:
    phase=[r for r in curve if r['mode']==m]
    print(m,'epochs 5/10/15/20/25/30/40/50/75/100',np.array([r['wf1'] for r in phase]).reshape(4,-1).mean(0).round(3))
    print(m,'peak epoch median',np.median([r['epoch'] for r in rows.values() if r['mode']==m]))
    if m=='tokens':
        print('Selection off',np.mean([r['selection_delta'] for r in rows.values() if r['mode']==m]))
