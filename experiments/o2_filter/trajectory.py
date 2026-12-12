"""Run from repository root. Compare equal-length windows and selected-epoch controls."""
import csv
import json
from pathlib import Path
from statistics import mean

root=Path('results/o2_filter')


def read(p):
    return json.loads(p.read_text())


def wf(row):
    return row['weighted_f1']*100


bare=read(root/'bare.json')['runs']
assert len(bare)==12
records=[]
for ds in ['iemocap','meld']:
    for seed in [0,1,42]:
        key=f'{ds}_O2_seed{seed}'
        orig=Path('results/dialogue_css_block_order_20261211/runs')/key
        lag=Path('results/o2_lag36/runs')/key
        ref=read(orig/'history.json')
        for mode,p in [('O2',orig),('Lag36',lag),('static',root/'runs'/('static-'+key)),
                       ('dynamic',root/'runs'/('dynamic-'+key))]:
            h=read(p/'history.json')
            assert len(h)==len(ref) and all((x['epoch'],x['learning_rate'])==(y['epoch'],y['learning_rate']) for x,y in zip(h,ref))
            peak=max(h,key=wf)
            epoch=peak['epoch']
            assert wf(peak)==wf(read(p/'best_test_metrics.json'))
            on=wf(peak)
            if mode=='O2':
                off=on
            elif mode=='Lag36':
                off=wf(read(p/'lag_off.json'))
            else:
                row=bare[p.name]
                assert row['checkpoint']==read(p/'verify.json')['checkpoint']
                off=100*row['bare']
            r=dict(dataset=ds,seed=seed,mode=mode,epoch=epoch,peak=on,bare=off,
                   path_gain=on-off,vs_same_epoch=off-wf(ref[epoch-1]),
                   vs_o2_peak=off-max(map(wf,ref)))
            for label,window in [('early',h[:10]),('middle',h[10:20]),('late',h[-10:]),('full',h)]:
                r[label+'_ce']=mean(x['train_loss'] for x in window)
                r[label+'_wf']=mean(map(wf,window))
            records.append(r)
    for mode in ['O2','Lag36','static','dynamic']:
        rows=[r for r in records if r['mode']==mode and r['dataset']==ds]
        print(ds,mode,'epochs',[x['epoch'] for x in rows],{k:round(mean(x[k] for x in rows),4) for k in list(rows[0])[4:]})
        print('bare vs same', [round(x['vs_same_epoch'],3) for x in rows])
with (root/'trajectory.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
    w.writeheader()
    w.writerows(records)
