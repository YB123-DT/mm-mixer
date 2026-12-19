import csv
from pathlib import Path
from statistics import mean,stdev
root=Path(__file__).resolve().parents[2]/'results'
out=root/'o2_component_kd'
with (out/'scores.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==30
with (root/'o2_component/summary.csv').open() as f:
    ref={(r['dataset'],r['method']):r for r in csv.DictReader(f)}
for ds in ['iemocap','meld']:
    for m in ['full','no_m','no_l','no_d','fixed_gate']:
        group=[r for r in rows if r['dataset']==ds and r['axis']==m]
        assert [r['seed'] for r in group]==['0','1','42']
        for r in group:assert abs(float(ref[ds,m]['seed'+r['seed']])-float(r['ce']))<1e-6
        print(ds,m,end=' ')
        for k in ('ce','kd','gain','full_gain_minus_gain'):
            v=[float(r[k]) for r in group]
            print(f'{mean(v):.3f}±{stdev(v):.3f}',end=' ')
        print(' '.join(f"{float(r['full_gain_minus_gain']):+.3f}" for r in group))
