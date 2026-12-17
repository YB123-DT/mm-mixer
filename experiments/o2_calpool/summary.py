from pathlib import Path
import json,statistics,csv
def read(p):return json.loads(p.read_text())
rows=[]
for s in (0,1,42):
    for name,folder in [('equal',Path(f'../O2_Table5_20261216/iemocap_teacher_{s}')),('calibrated',Path('.'))]:
        d=folder/'runs'/f'iemocap_O2_seed{s}'
        r=read(d/'best_test_metrics.json')
        h=read(d/'history.json')
        assert len(h)==100 and max(x['weighted_f1'] for x in h)==r['weighted_f1']
        rows.append([name,s,r['epoch'],100*r['weighted_f1'],100*r['macro_f1']])
with open('scores.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['method','seed','epoch','wf1','macro'])
    w.writerows(rows)
for j in range(2):
    v=[x[3] for x in rows[j::2]]
    print(v,statistics.mean(v),statistics.stdev(v))
