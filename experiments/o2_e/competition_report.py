"""Paired, per-seed reporting for complete competition runs."""
import csv
from pathlib import Path
from statistics import mean, stdev

from conditional_report import collect

modes = ['mean']+sorted(d.name.split('_')[1] for d in Path('.').glob('iemocap_*_0'))
with open('competition.csv','w') as f:
    out = csv.writer(f,lineterminator='\n')
    out.writerow('dataset mode seed peak_epoch peak_wf1 peak_acc val_epoch val_selected_wf1 delta_peak delta_val'.split())
    datasets = ('iemocap', 'f4', 'meld') if all(Path(f'meld_{m}_0').is_dir() for m in modes[1:]) else ('iemocap','f4')
    for ds in datasets:
        for mode in modes:
            rows = [collect(ds,mode,s) for s in (0,1,42)]
            if mode=='mean':
                ref = rows
            for s,row,b in zip((0,1,42),rows,ref):
                out.writerow([ds,mode,s,*row,row[1]-b[1],row[4]-b[4] if ds=='f4' else ''])
            for k in ([1,4] if ds=='f4' else [1]):
                values = [r[k] for r in rows]
                delta = [r[k]-b[k] for r,b in zip(rows,ref)]
                print(ds,mode,k,[round(v,3) for v in values],round(mean(values),4),round(stdev(values),4),
                      'change',round(mean(delta),4),'wins',sum(d>0 for d in delta))
