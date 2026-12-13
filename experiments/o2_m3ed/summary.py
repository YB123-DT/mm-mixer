"""Validate completed runs and export only aggregate metrics."""
from pathlib import Path
import json
import statistics
import sys

seeds = [0,1,42]
groups = {f'f{i}/{mode}':50 for i in range(1,5) for mode in ['ce','kd']}
if '--o2-only' not in sys.argv:
    groups.update(css=100,sdt=50,cdcp=30)
stats = {}
for group,epochs in groups.items():
    rows = []
    for seed in seeds:
        path = Path(f'{group}_{seed}/metrics.json')
        r = json.loads(path.read_text())
        assert r['selection']=='val_wf1' and r['seed']==seed and len(r['val'])==epochs
        best = max(range(epochs),key=lambda i:r['val'][i]['wf1'])
        assert best+1==r['epoch'] and len(r['test']['class_f1'])==7
        rows.append(dict(seed=seed,epoch=best+1,val_wf1=r['val'][best]['wf1'],**r['test']))
    stats[group] = dict(runs=rows)
    for key in ('acc','wf1'):
        values = [v[key] for v in rows]
        stats[group][key] = dict(mean=statistics.mean(values),sd=statistics.stdev(values))
    print(group,*(round(r['wf1'],3) for r in rows),round(stats[group]['wf1']['mean'],3),
          round(stats[group]['wf1']['sd'],3),round(stats[group]['acc']['mean'],3))
out = 'o2.json' if '--o2-only' in sys.argv else 'summary.json'
Path(out).write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
