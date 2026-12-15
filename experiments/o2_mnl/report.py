import csv
import json
from pathlib import Path
from statistics import mean, stdev
import math


def read(p):
    return json.loads(p.read_text())


def baseline(ds,s):
    if ds=='f1':
        d=Path(f'../O2_M3ED_F1Peak_20261214/peak0.0_{s}')
        r=read(d/'verified.json')
        assert r['reproduced'] and max(r['test_curve'])==r['wf1']
        return r['epoch'],r['wf1'],r['val_selected']
    d=Path(f'../O2_KDHigh_20261213/{ds}/base/{ds}_O2_seed{s}')
    r=read(d/'best_test_metrics.json')
    return r['epoch'],100*r['weighted_f1'],''


rows=[]
edges=[]
for ds in ('iemocap','meld','f1'):
    for group in ('N0','N1','N2','N3','N4'):
        scores=[]
        for s in (0,1,42):
            e,b,v0=baseline(ds,s)
            if group=='N0':
                rows.append([ds,group,s,e,b,0,v0]+['']*6)
                scores.append(b)
                continue
            d=Path(f'{ds}_{group}_{s}')
            if not (d/'verified.json').exists():
                continue
            meta=read(d/'job.json')
            assert (meta['ds'],meta['group'],meta['seed'])==(ds,group,s)
            v=read(d/'verified.json')
            if ds!='f1':
                r=d/f'runs/{ds}_O2_seed{s}'
                curve=[100*x['weighted_f1'] for x in read(r/'history.json')]
                assert read(r/'status.json')['state']=='complete'
            else:
                curve=read(d/'curve.json')
                assert v['val_selected']==read(d/'metrics.json')['test']['wf1']
            assert len(curve)==(100 if ds=='iemocap' else 50)
            assert v['peak']==max(curve) and v['epoch']==curve.index(max(curve))+1
            aux=[v['aux'][k][key] for key in ('wf1','n') for k in 'tav']
            assert all(math.isfinite(x) for x in aux)
            rows.append([ds,group,s,v['epoch'],v['peak'],v['peak']-b,v.get('val_selected','')]+aux)
            edges.append([ds,group,s]+[v['edges'][i][j] for i in range(3) for j in range(3) if i!=j]+v['terms'])
            scores.append(v['peak'])
        if len(scores)==3:
            print(ds,group,round(mean(scores),4),round(stdev(scores),4))
print('Verified',len(rows))
if len(rows)==45:
    for name,header,values in [('scores','peak_epoch peak delta val_selected t a v n_t n_a n_v',rows),
                               ('guidance','ta tv at av vt va aux extra neg',edges)]:
        with open(name+'.csv','w') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(('dataset group seed '+header).split())
            w.writerows(values)
