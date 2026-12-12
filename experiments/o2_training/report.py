"""Run from repo root after copying compact training artifacts."""
import csv
import json
from pathlib import Path
from statistics import mean,stdev

root=Path('results/o2_training')
seeds=[0,1,42]
modes=['base32','rot32','fast32','init32','base16','rot16','base8','rot8']
def read(p):
    return json.loads(p.read_text())
def export(name,rows):
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
scores=[]
curves=[]
paths={}
summary=[]
for mode in modes:
    bs=int(''.join(x for x in mode if x.isdigit()))
    steps=(120+bs-1)//bs
    for seed in seeds:
        key=f'iemocap_O2_seed{seed}'
        ref=root.parent/'dialogue_css_block_order_20261211/runs'/key
        dest=ref if mode=='base32' else root/'runs'/f'{mode}-{key}'
        a,b=[read(d/'config.json') for d in (ref,dest)]
        for k in ('model','pickle_sha256','train_dialogue_ids','test_dialogue_ids'):
            assert a[k]==b[k]
        for k,v in a['training'].items():
            if k not in ('batch_size','output'):
                assert b['training'][k]==v
        assert b['training']['batch_size']==bs
        if mode!='base32':
            assert read(dest/'verify.json')['reloaded']
            assert read(dest/'status.json')['state']=='complete'
        h=read(dest/'history.json')
        assert [r['epoch'] for r in h]==list(range(1,101))
        assert all(r.get('steps',r['epoch']*4)==steps*r['epoch'] for r in h)
        if mode=='fast32':
            assert all(abs(r['learning_rates'][1]-10*r['learning_rate'])<1e-12 for r in h)
        if mode in ('rot32','fast32'):
            archive=root.parent/'o2_operators'
            if mode=='fast32':
                archive=archive/'angle10'
            prev=read(archive/'runs'/('rotation-'+key)/'history.json')
            assert all(x['weighted_f1']==y['weighted_f1'] and x['train_loss']==y['train_loss'] for x,y in zip(h,prev))
        v=[100*x['weighted_f1'] for x in h]
        paths[mode,seed]=v
        base=paths['base'+str(bs),seed]
        peak=v.index(max(v))
        fixed=base.index(max(base))
        assert read(dest/'best_test_metrics.json')['epoch']==peak+1
        scores.append(dict(mode=mode,seed=seed,peak=max(v),peak_epoch=peak+1,peak_steps=steps*(peak+1),
            delta_peak=max(v)-max(base),at_base_peak=v[fixed]-base[fixed],final=v[-1],last10=mean(v[-10:]),
            delta_last10=mean(v[-10:])-mean(base[-10:]),step120=v[120//steps-1],mae=mean(abs(x-y) for x,y in zip(v,base))))
        if mode.startswith('base'):
            continue
        for r in h:
            assert r['fixes']+r['breaks']<=r['flips']
            curves.append(dict(mode=mode,seed=seed,epoch=r['epoch'],steps=r['steps'],degrees=r['angle_deg'],
                drift=r['drift_deg'],delta_off=100*(r['weighted_f1']-r['off_wf1']),flips=r['flips'],
                fixes=r['fixes'],breaks=r['breaks'],wf1=100*r['weighted_f1']))
    g=scores[-3:]
    avg={k:mean(x[k] for x in g) for k in g[0] if k not in ('mode','seed')}
    print(mode, ' '.join(f"{x['peak']:.3f}" for x in g),*(f'{avg[k]:.3f}' for k in ('peak','delta_peak','at_base_peak','last10','delta_last10','final','step120')))
    summary.append(dict(mode=mode,sd=stdev(x['peak'] for x in g),**avg))
export('scores.csv',scores)
export('summary.csv',summary)
export('trajectory.csv',curves)
for mode in modes:
    if mode.startswith('base'):
        continue
    for start,end in [(1,10),(11,30),(31,60),(61,90),(91,100)]:
        g=[x for x in curves if x['mode']==mode and start<=x['epoch']<=end]
        print(mode,end,*(round(mean(x[k] for x in g),3) for k in ('degrees','drift','delta_off','flips')))
