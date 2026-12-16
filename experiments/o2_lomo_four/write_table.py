"""From the repository root, compare three matched student seeds per method."""
import csv
from pathlib import Path

out=Path('results/o2_lomo_four')
with (out/'summary.csv').open() as f:
    new={(r['dataset'],r['method']):r for r in csv.DictReader(f)}
with (out.parent/'o2_lomo_students/summary.csv').open() as f:
    old={(r['ds'],r['mode']):r for r in csv.DictReader(f)}
table=['|设置|3 TAV|12 加权|4 等权|4 加权|4 加权 − 12 加权|4 加权 − 4 等权|',
       '|---|---:|---:|---:|---:|---:|---:|']
for ds in ('iemocap','meldA','meldB','f1','f4'):
    equal,brier=new[ds,'equal'],new[ds,'brier']
    full=old[ds,'full']
    for r in (equal,brier):
        assert abs(float(r['wf1'])-float(full['wf1'])-float(r['delta_full']))<1e-8
    values=[f"{float(r['wf1']):.2f} ± {float(r['sd']):.2f}" for r in (old[ds,'mean'],full,equal,brier)]
    values.extend(f"{float(brier['wf1'])-float(r['wf1']):+.2f}" for r in (full,equal))
    table.append('|'+ds+'|'+'|'.join(values)+'|')
print('\n'.join(table))
