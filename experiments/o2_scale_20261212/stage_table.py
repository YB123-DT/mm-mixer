from pathlib import Path
from statistics import mean
import json
import csv

root=Path('results/o2_scale_20261212')
a=json.loads((root/'stages_view.json').read_text())
assert len(a)==6
with (root/'stage_table.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['dataset','stage','T','A','V','avg','seed0','seed1','seed42'])
    for ds in ('iemocap','meld'):
        group=[x for x in a if x['ds']==ds]
        assert [r['seed'] for r in group]==[0,1,42]
        for k in group[0]['stages']:
            values=[r['stages'][k] for r in group]
            slots=[mean(v[m] for v in values) for m in 'TAV']
            row=[ds,k,*slots,mean(slots),*[mean(v.values()) for v in values]]
            w.writerow(row)
            print(ds,k,*[round(x,3) for x in row[5:]])
