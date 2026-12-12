"""Verify protocol equality, then compare matched fold/seed validation scores."""
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean
from math import isfinite

root = Path('results/o2_diff')
def read(path):
    return json.loads(path.read_text())

def save(name, rows):
    with (root/name).open('w') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

modes = ['baseline'] + read(Path(__file__).with_name('plan.json'))
folds = range(1,5)
seeds = (0,1,42)
rows = {}
for f,s in product(folds,seeds):
    for m in modes:
        base = root if m!='baseline' else root.parent/'o2_general'
        p = base/'runs'/f'{m}-Ses0{f}-iemocap_O2_seed{s}'
        c = read(p/'config.json')
        t = c['training']
        assert t.pop('axis_mode')==m
        t.pop('output')
        assert t['selection']=='dev' and t['seed']==s and 'test_ids' not in t
        assert c['parameter_count']==2608258 and c['model']['causal']
        train,dev = c['train_dialogue_ids'],c['dev_dialogue_ids']
        assert len(set(train+dev))==len(train+dev)==120
        assert all(k.startswith(f'Ses0{f}') for k in dev)
        assert all(k[:5] in {f'Ses0{i}' for i in folds if i!=f} for k in train)
        protocol = (t,c['model'],c['pickle_sha256'],train,dev)
        if m=='baseline':
            ref = protocol
        assert protocol==ref
        h = read(p/'history.json')
        v = read(p/'verify.json')
        assert read(p/'status.json')['state']=='complete' and v['reloaded'] and v['mode']==m
        assert [r['epoch'] for r in h]==list(range(1,101))
        x = [r['weighted_f1']*100 for r in h]
        assert all(isfinite(r['train_loss']) and isfinite(r['weighted_f1']) for r in h)
        best = read(p/'best_dev_metrics.json')
        assert best['epoch']==x.index(max(x))+1 and best['selection']=='strict_peak_dev_wf1'
        assert v['probe']['on'][0]*100==max(x)
        off,flips = v['probe']['all' if m!='baseline' else 'on']
        rows[f,s,m] = dict(session=f,seed=s,mode=m,n=v['n'],epoch=best['epoch'],
            fixed=x[19],peak=max(x),near=mean(x[14:25]),tail=mean(x[-10:]),
            macro20=100*h[19]['macro_f1'],acc20=100*h[19]['accuracy'],
            off_delta=100*off-max(x),flips=flips,
            **{k:100*a for k,a in zip(c['classes'],h[19]['class_f1'])})
for m,s in product(modes,seeds):
    assert sum(rows[f,s,m]['n'] for f in folds)==5810
save('scores.csv',list(rows.values()))
paired = []
for m in modes:
    g = [r for r in rows.values() if r['mode']==m]
    print(m,{k:round(mean(r[k] for r in g),4) for k in list(g[0])[5:]})
    if m=='baseline':
        continue
    for f in folds:
        diff = {k:mean(rows[f,s,m][k]-rows[f,s,'baseline'][k] for s in seeds)
                for k in ('fixed','peak','near','tail','macro20','acc20')}
        paired.append(dict(mode=m,session=f,**diff))
    group = [r for r in paired if r['mode']==m]
    wins = sum(r['fixed']>0 for r in group)
    print('folds',[(round(r['fixed'],3),round(r['peak'],3)) for r in group],
          'advance',wins>=3 and all(mean(r[k] for r in group)>0 for k in ('fixed','peak')))
    for s in seeds:
        d = [rows[f,s,m]['fixed']-rows[f,s,'baseline']['fixed'] for f in folds]
        print(s,round(mean(d),3),sum(i>0 for i in d))
save('paired.csv',paired)
