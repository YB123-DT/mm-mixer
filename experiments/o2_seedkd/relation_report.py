"""Validate all endpoints and summarize paired seed differences."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

rows = []
for ds in ('iemocap','meld'):
    configs = []
    stats = {}
    modes = ('kd','mean_first','gram_first')
    for mode in modes:
        for seed in (0,1,42):
            name = f'{ds}_{mode}_{seed}'
            d = Path(name)
            assert Path(name+'.exit').read_text()=='0'
            cfg = json.loads((d/'config.json').read_text())
            configs.append({k:v for k,v in cfg.items() if k not in ('mode','seed','gpu','relation_weight')})
            assert cfg['seed']==seed and cfg['mode']==mode
            with (d/'scores.csv').open() as f:
                run = list(csv.DictReader(f))
            assert [int(r['epoch']) for r in run]==[cfg['epochs']//2,cfg['epochs']]
            for r in run:
                epoch = int(r['epoch'])
                assert r['sha256']==hashlib.sha256((d/f'{epoch}.pt').read_bytes()).hexdigest()
                stats.setdefault((epoch,mode),[]).append(float(r['wf1']))
                rows.append(r)
    assert all(c==configs[0] for c in configs)
    for epoch in (cfg['epochs']//2,cfg['epochs']):
        for mode in modes:
            a = stats[epoch,mode]
            print(ds,epoch,mode,*(round(x,3) for x in a),round(mean(a),3),round(stdev(a),3))
        for mode in modes[:2]:
            diff = [x-y for x,y in zip(stats[epoch,'gram_first'],stats[epoch,mode])]
            print('gram_first minus',mode,*(round(x,3) for x in diff),round(mean(diff),3))
with open('scores.csv','w') as f:
    writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
