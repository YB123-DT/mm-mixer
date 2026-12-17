import csv,json,statistics as st
from pathlib import Path
import numpy as np
base=Path('../O2_KDHigh_20261213/iemocap/T1_A1')
rows=[]
def read(p):return json.loads(p.read_text())
for s in [0,1,42]:
    assert Path(str(s),'verified').exists()
    for mode,p in [('D4',base),('D2',Path(str(s)))]:
        d=p/'runs'/f'iemocap_O2_seed{s}'
        m=read(d/'best_test_metrics.json')
        h=read(d/'history.json')
        assert len(h)==100 and m['weighted_f1']==max(v['weighted_f1'] for v in h)
        rows.append([mode,s,m['epoch'],100*m['weighted_f1'],100*m['macro_f1'],100*m['accuracy']])
with open('scores.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['mode','seed','epoch','WF1','macro','ACC'])
    w.writerows(rows)
print(rows)
for k in (0,1):
    v=[r[3] for r in rows[k::2]]
    print(st.mean(v),st.stdev(v))
print('difference',np.array([r[3] for r in rows]).reshape(3,2)@[1,-1])
for key,r in read(Path('audit.json')).items():
    print(key,*(round(r[v],4) for v in ['flip','js','full_gap','other_gap','top1_flip']),*[round(r[v]['flip'],2) for v in ('same_top1','high_conf','full_correct')])
