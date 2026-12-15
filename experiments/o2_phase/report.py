"""Summarize only fully verified runs. Execute inside the isolated biggpu directory."""
import csv
import json
from pathlib import Path
import statistics


def read(p):
    return json.loads(p.read_text())


def result(ds,g,s):
    baseline = g=='P0'
    ie = ds=='iemocap'
    d = Path(f'{ds}_{g}_{s}')
    if baseline:
        d = Path('../O2_KDHigh_20261213/iemocap/T1_A1') if ie else Path(f'../O2_M3ED_{ds.upper()}Peak_20261214/peak1.0_{s}')
    if ie:
        r = d/f'runs/iemocap_O2_seed{s}'
        status=read(r/'status.json')
        assert status['state']=='complete' and status['epochs']==100
        curve=[v['weighted_f1']*100 for v in read(r/'history.json')]
        assert len(curve)==100
        best=read(r/'best_test_metrics.json')
        assert best['weighted_f1']*100==max(curve) and best['epoch']==curve.index(max(curve))+1
        epoch=best['epoch']
        score=max(curve)
        val=''
    else:
        v=read(d/'verified.json')
        cfg=read(d/('config.json' if baseline else 'baseline_config.json'))
        assert cfg['seed']==s and cfg['temperature']==1 and cfg['kd_weight']==1
        curve=v['test_curve'] if baseline else read(d/'curve.json')
        assert len(curve)==50
        score=max(curve)
        epoch=curve.index(score)+1
        val=v['val_selected']
        if baseline:
            assert v['reproduced'] and score==v['wf1']
        else:
            assert val==read(d/'metrics.json')['test']['wf1']
    if not baseline:
        v=read(d/'verified.json')
        assert score==v['peak'] and epoch==v['epoch']
        info=read(d/'job.json')
        assert info['seed']==s and info['group']==g and info['ds']==ds
    phase = 'selected' if baseline else 'all' if g=='P1' else info['target']['epochs'][info['order'][epoch-1]]
    return [ds,g,s,epoch,score,val,phase]


rows=[]
for ds in ('iemocap','f4','f1'):
    for g in ('P0','P1','P2','P3'):
        scores=[]
        for s in (0,1,42):
            if g!='P0' and not Path(f'{ds}_{g}_{s}/verified.json').is_file():
                continue
            row=result(ds,g,s)
            rows.append(row)
            scores.append(row[4])
        if len(scores)==3:
            print(ds,g,' '.join(f'{v:.3f}' for v in scores),f'{statistics.mean(scores):.4f} ± {statistics.stdev(scores):.4f}')
print(len(rows),'verified')
if len(rows)==36:
    with open('scores.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['dataset','group','seed','peak_epoch','peak_wf1','val_selected_test_wf1','teacher_epoch_at_peak'])
        w.writerows(rows)
