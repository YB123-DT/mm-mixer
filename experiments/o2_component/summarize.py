"""Regenerate the component table from the verified runs and archived O2."""
import csv
import json
import statistics as st
from pathlib import Path

root = Path(__file__).resolve().parents[2] / 'results'
dest = root/'o2_component'
scores = {}
with (root/'o2_axes/scores.csv').open() as src:
    for r in csv.DictReader(src):
        if r['mode']=='baseline':
            scores['full',r['dataset'],int(r['seed'])] = float(r['peak'])
records = json.loads((dest/'records.json').read_text())
records.extend(json.loads((dest/'ld_records.json').read_text()))
for r in records:
    key = r['mode'],r['dataset'],r['seed']
    assert key not in scores and r['selection']=='strict_peak_test_wf1'
    scores[key] = 100*r['weighted_f1']
assert len(scores)==42
with (dest/'summary.csv').open('w') as out:
    writer=csv.writer(out,lineterminator='\n')
    writer.writerow(['method','dataset','seed0','seed1','seed42','mean','sd','full_minus_variant','full_wins'])
    for mode in ['full','no_m','no_l','no_d','pooled','no_decay','fixed_gate']:
        for ds in ['iemocap','meld']:
            seeds=[0,1,42]
            values=[scores[mode,ds,i] for i in seeds]
            diff=[scores['full',ds,i]-scores[mode,ds,i] for i in seeds]
            writer.writerow([mode,ds,*values,st.mean(values),st.stdev(values),st.mean(diff),sum(d>0 for d in diff)])
