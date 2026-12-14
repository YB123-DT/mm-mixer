"""Consolidate complete, paired endpoints on the training server."""
import sys
import csv
import hashlib
import itertools
import json
from pathlib import Path
import statistics as st

wide = '--wide' in sys.argv
modes = ('past384','both384') if wide else ('past','both','ff','fr')
large = '--30m' in sys.argv
if large:
    modes = ('both992', 'past992')
seeds = (0,1,42)
results = []
for ds in ('iemocap','meld'):
    summary = {}
    cfgs = []
    for mode,seed in itertools.product(modes,seeds):
        name = f'{ds}_{mode}_{seed}'
        d = Path(name)
        assert Path(name+'.exit').read_text()=='0'
        cfg = json.loads((d/'config.json').read_text())
        cfgs.append({k:v for k,v in cfg.items() if k not in ('mode','seed','gpu','params')})
        with (d/'metrics.csv').open() as f:
            rows = list(csv.DictReader(f))
        assert [int(r['epoch']) for r in rows]==[cfg['epochs']//5,cfg['epochs']]
        for r in rows:
            assert (ds,mode,seed)==(r['dataset'],r['mode'],int(r['seed']))
            assert hashlib.sha256((d/(r['epoch']+'.pt')).read_bytes()).hexdigest()==r['sha256']
            summary.setdefault((int(r['epoch']),mode),[]).append(float(r['wf1']))
            results.append(r)
    assert all(c==cfgs[0] for c in cfgs)
    for epoch in (cfg['epochs']//5,cfg['epochs']):
        for mode in modes:
            a = summary[epoch,mode]
            print(ds,epoch,mode,*(round(v,3) for v in a),round(st.mean(a),3),round(st.stdev(a),3))
        for mode in (() if wide or large else ('both','ff')):
            print('fr minus',mode,[round(a-b,3) for a,b in zip(summary[epoch,'fr'],summary[epoch,mode])])
with open('scores.csv','w',newline='') as f:
    writer = csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(results)
