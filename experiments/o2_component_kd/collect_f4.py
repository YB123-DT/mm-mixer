"""Run from O2_F4Abl_1219 after all four queues finish."""
import csv,json,statistics
from pathlib import Path
base=Path('../O2_M3ED_20261213/f4')
rows=[]
for axis in ('kd','no_m','no_l','no_d','fixed_gate','ce'):
    values=[]
    for seed in (0,1,42):
        folder=(base if axis in ('kd','ce') else Path('.'))/f'{axis}_{seed}'
        m=json.loads((folder/'metrics.json').read_text())
        scores=[x['wf1'] for x in m['val']]
        assert m['seed']==seed and m['selection']=='val_wf1' and len(scores)==50
        assert m['epoch']==scores.index(max(scores))+1 and (folder/'best.pt').stat().st_size
        t=m['test']
        values.append(t['wf1'])
        rows.append([axis,seed,m['epoch'],max(scores),t['wf1'],t['acc'],*t['class_f1']])
    print(axis,*[round(x,3) for x in values],round(statistics.mean(values),3),round(statistics.stdev(values),3))
with open('f4_scores.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['variant','seed','epoch','val_wf1','test_wf1','acc',*json.loads((base/'config.json').read_text())['labels']])
    w.writerows(rows)
