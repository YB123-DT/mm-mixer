import csv
import sys
import json
from pathlib import Path
from statistics import mean,stdev
import math


def read(p):
    return json.loads(p.read_text())


def baseline(ds,kd,s):
    if ds in ('iemocap','meld'):
        root=Path('../O2_KDHigh_20261213')/ds
        d=root/('T1_A1/runs' if kd else 'base')/f'{ds}_O2_seed{s}'
        v=read(d/'best_test_metrics.json')
        return v['epoch'],100*v['weighted_f1'],''
    d=Path(f'../O2_M3ED_{ds.upper()}Peak_20261214/peak{int(kd)}.0_{s}')
    v=read(d/'verified.json')
    assert v['reproduced'] and v['wf1']==max(v['test_curve'])
    return v['epoch'],v['wf1'],v['val_selected']


groups = ('M3','M4') if sys.argv[1:]==['gates'] else ('M1','M2')
datasets = ('iemocap','f4','f1')
if sys.argv[1:] == ['projection']:
    groups = ('M5','M6','M7','M8')
    datasets = ('f4',)
if sys.argv[1:] == ['cross']:
    groups = ('M7_light','M7','M8','M4_nodetach')
    datasets = ('iemocap','meld','f1','f4')
rows=[]
stats=[]
for ds in datasets:
    for group in groups:
        scores=[]
        for s in (0,1,42):
            e0,b,v0=baseline(ds,group=='M2',s)
            d=Path(f'{ds}_{group}_{s}')
            if sys.argv[1:] == ['cross'] and ds=='f4' and group in ('M7','M8'):
                d=Path('../O2_MSCR_Projection_20261215')/d
            if not (d/'verified.json').exists():
                continue
            meta=read(d/'job.json')
            assert (meta['ds'],meta['group'],meta['seed'])==(ds,group,s)
            v=read(d/'verified.json')
            if ds in ('iemocap','meld'):
                r=d/f'runs/{ds}_O2_seed{s}'
                curve=[100*x['weighted_f1'] for x in read(r/'history.json')]
                assert read(r/'status.json')['state']=='complete'
            else:
                curve=read(d/'curve.json')
                assert v['val_selected']==read(d/'metrics.json')['test']['wf1']
            assert v['peak']==max(curve) and v['epoch']==curve.index(max(curve))+1
            with open(d/'sensitivity.csv') as f:
                trace=list(csv.reader(f))[1:]
            assert len(trace)==len(curve)==(100 if ds=='iemocap' else 50)
            assert all(int(t[0])==i and all(math.isfinite(float(x)) for x in t) for i,t in enumerate(trace,1))
            stats.extend([[ds,group,s]+t for t in trace])
            rows.append([ds,group,s,e0,b,v['epoch'],v['peak'],v['peak']-b,v0,v.get('val_selected','')])
            scores.append(v['peak'])
        if len(scores)==3:
            print(ds,group,scores,mean(scores),stdev(scores))
print('Verified',len(rows))
if len(rows)==len(groups)*len(datasets)*3:
    for name,header,values in [('scores','base_epoch base_peak peak_epoch peak delta base_val_selected val_selected',rows),
                               ('sensitivity','epoch js_t js_a js_v gate dom syn penalty',stats)]:
        with open(name+'.csv','w') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(('dataset group seed '+header).split())
            w.writerows(values)
