"""Verify all M3ED runs against their paired replay and summarize both selection rules."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def read(p):
    return json.loads(p.read_text())


with open('m3.csv','w') as f:
    writer = csv.writer(f,lineterminator='\n')
    writer.writerow(['features','method','seed','peak_epoch','peak_test_wf1','peak_acc',
                     'val_epoch','val_selected_test_wf1','delta_peak','delta_val_selected'])
    for ds in ('f1','f4'):
        root = Path(f'../O2_M3ED_{ds.upper()}Peak_20261214')
        for mode in ('CE','E0','E1','E2','E3','E4','E5'):
            records = []
            for s in (0,1,42):
                baseline = root/f'peak1.0_{s}'
                path = {'CE':root/f'peak0.0_{s}','E0':baseline}.get(mode,Path(f'{ds}_{mode}_{s}'))
                ref = read(baseline/'config.json')
                cfg = read(path/'config.json')
                for key in ('seed','pickle','sha256','epochs','lr','batch_size','wd','dropout','temperature','target_sha256'):
                    assert ref[key] == cfg[key]
                assert cfg['kd_weight'] == (0 if mode=='CE' else 1)
                r = read(path/'verified.json')
                b = read(baseline/'verified.json')
                metrics = read(path/'metrics.json')
                assert r['seed']==s and len(r['test_curve'])==len(metrics['val'])==50
                assert r['wf1']==max(r['test_curve'])==r['test_curve'][r['epoch']-1]
                assert r['val_epoch']==1+max(range(50),key=lambda i:metrics['val'][i]['wf1'])
                assert r['val_selected']==r['test_curve'][r['val_epoch']-1]==metrics['test']['wf1']
                vals = [r['wf1'],r['val_selected'],r['wf1']-b['wf1'],r['val_selected']-b['val_selected']]
                writer.writerow([ds,mode,s,r['epoch'],vals[0],r['acc'],r['val_epoch'],*vals[1:]])
                records.append(vals)
            print(ds,mode,*[f'{mean(x):.3f}±{stdev(x):.3f}' for x in zip(*records)],
                  'wins',sum(x[2]>0 for x in records),sum(x[3]>0 for x in records))
