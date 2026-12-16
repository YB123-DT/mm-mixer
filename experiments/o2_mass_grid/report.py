"""Verify reused endpoints and generate means and paired deltas for all fixed alphas."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

root = Path('results/o2_mass_grid')
records = json.loads((root/'records.json').read_text())
data = {(x['dataset'], x['alpha'], x['seed']):x for x in records}
assert len(records)==len(data)==81
alphas = [i/10 for i in (*range(6),6,8,10)]
seeds = [0,1,42]
corpora = ['iemocap','meld','f4']
out = []
for ds in corpora:
    with (root.parent/'o2_view_transfer'/f'{ds}_factor_seeds.csv').open() as f:
        compared = 0
        for ref in csv.DictReader(f):
            if ref['selection']!=('val' if ds=='f4' else 'peak') or ref['mode'] not in ('mean','mass'):
                continue
            x=data[ds,0 if ref['mode']=='mean' else .5,int(ref['seed'])]
            assert abs(x['wf1']-float(ref['wf1']))<1e-5
            compared+=1
        assert compared==6
    for a in alphas:
        group=[data[ds,a,s] for s in seeds]
        scores=[r['wf1'] for r in group]
        row=dict(dataset=ds,alpha=a)
        row.update({f'seed_{s}':x for s,x in zip(seeds,scores)})
        row.update(wf1=mean(scores),sd=stdev(scores),
                   acc=mean(r['acc'] for r in group),macro=mean(r['macro'] for r in group),
                   val_wf1=mean(r['val_wf1'] for r in group) if ds=='f4' else '')
        for k in [0,.5]:
            diffs=[x-data[ds,k,s]['wf1'] for s,x in zip(seeds,scores)]
            row[f'delta_vs_{k}']=mean(diffs)
            row[f'wins_vs_{k}']=sum(x>0 for x in diffs)
        out.append({k:round(v,5) if isinstance(v,float) else v for k,v in row.items()})
with (root/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n')
    w.writeheader()
    w.writerows(out)
print('M3ED selection by mean validation WF1',max([x for x in out if x['dataset']=='f4'],key=lambda r:r['val_wf1']))
for a in alphas:
    print(a, *(f"{r['wf1']:.2f} ± {r['sd']:.2f}" for r in out if r['alpha']==a))
