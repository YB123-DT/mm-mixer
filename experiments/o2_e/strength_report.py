"""Compare peak scores at matched seeds. Also check the M3ED validation-selected test."""
import csv
from statistics import mean, stdev
from conditional_report import collect

with open('strength.csv','w') as f:
    out = csv.writer(f,lineterminator='\n')
    out.writerow(['dataset','weight','seed','peak_epoch','peak_wf1','peak_acc','val_epoch','val_selected_wf1','delta_peak'])
    for ds in ('iemocap','f4'):
        for mode in ('mean','half','double','quad','unit'):
            rows = [collect(ds,mode,s) for s in (0,1,42)]
            if mode=='mean':
                ref = rows
            for s,row,b in zip((0,1,42),rows,ref):
                out.writerow([ds,mode,s,*row,row[1]-b[1]])
            for k in ([1,4] if ds=='f4' else [1]):
                values = [r[k] for r in rows]
                print(ds,mode,k,[round(v,3) for v in values],round(mean(values),4),round(stdev(values),4))
