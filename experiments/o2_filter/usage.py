"""Compute empirical branch retention on available targets by layer and modality."""
import csv
import json
from pathlib import Path

root=Path('results/o2_filter')
rows=[]
for p in sorted((root/'runs').glob('*/diagnosis.json')):
    mode,key=p.parent.name.split('-')
    ds,_,seed=key.split('_')
    for i,layer in enumerate(json.loads(p.read_text())['slot_hist'],1):
        for slot,h in zip('TAV',layer):
            rates=[sum(n for j,n in enumerate(h,1) if j & bit)/sum(h) for bit in (1,2,4)]
            rows.append([ds,mode,seed[4:],i,slot,sum(h),*rates,1-max(h)/sum(h)])
assert len(rows)==72
with (root/'usage.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['dataset','mode','seed','layer','slot','valid','sync','temporal','lag','nonmodal_fraction'])
    w.writerows(rows)
