"""Read-only export. Run on biggpu in O2_ThreeViews_20261215 with Python 3."""
import csv
import hashlib
import json
import sys
from pathlib import Path

def read(p):
    return json.loads(p.read_text())

writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['dataset','replacement','seed','selection','epoch','wf1','target_sha256'])
code = hashlib.sha256(Path('three.py').read_bytes()).hexdigest()
for ds in ('iemocap','meld','f1','f4'):
    full = None
    for v in ('tv','ta','av'):
        src = Path(f'{ds}_{v}_teacher')
        meta = read(src/'teachers.json')
        assert meta['cache'] == hashlib.sha256((src/'targets.pt').read_bytes()).hexdigest()
        assert meta['weights'] == [1/3]*3 and meta['alpha'] == meta['temperature'] == 1
        assert meta['seeds'] == [0,1,42]
        if full is None:
            full = meta['teachers'][:2]
        assert full == meta['teachers'][:2]
        for s in (0,1,42):
            run = Path(f'{ds}_{v}_{s}')
            job = read(run/'job.json')
            assert (run/'verified').exists() and job['code'] == code
            assert (job['ds'],job['view'],job['seed']) == (ds,v,s)
            if ds.startswith('f'):
                row = read(run/'metrics.json')
                assert row['seed'] == s and row['selection'] == 'val_wf1'
                assert row['val'][row['epoch']-1]['wf1'] == max(t['wf1'] for t in row['val'])
                score = row['test']['wf1']
            else:
                path = run/'runs'/f'{ds}_O2_seed{s}'
                row = read(path/'best_test_metrics.json')
                assert read(run/f'{ds}.json')['cache'] == meta['cache']
                assert row['weighted_f1'] == max(t['weighted_f1'] for t in read(path/'history.json'))
                score = 100*row['weighted_f1']
            writer.writerow([ds,v,s,row['selection'],row['epoch'],score,meta['cache']])
