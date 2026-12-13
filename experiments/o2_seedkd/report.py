"""Validate matched runs and export aggregate metrics without predictions."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import sys

root = Path(sys.argv[1])
here = Path(__file__).resolve().parent
results = here.parents[1] / 'results'
base = results / 'dialogue_css_block_order_20261211' / 'runs'
out = results / 'o2_seedkd'
out.mkdir(exist_ok=True)


def load(path):
    return json.loads(path.read_text())


assert (root/'controller.log').read_text().strip() == 'complete'
for line in (root/'manifest.txt').read_text().splitlines():
    digest, name = line.split()
    assert hashlib.sha256((here/name).read_bytes()).hexdigest() == digest
audit = dict(jobs=(root/'jobs.txt').read_text().splitlines(), runs={})
rows = []
for ds in ('iemocap', 'meld'):
    for seed in (0, 1, 42):
        key = f'{ds}_O2_seed{seed}'
        d = root/'runs'/key
        assert (root/'logs'/f'check_kd_{ds}_{seed}').read_text().strip() == f'runs/{key} verified'
        c, b = [load(p/'config.json') for p in (d, base/key)]
        for k in ('model','parameter_count','source_sha256','pickle_sha256','train_dialogue_ids','test_dialogue_ids','classes'):
            assert c[k] == b[k], k
        for k, v in b['training'].items():
            if k != 'output':
                assert c['training'][k] == v, k
        assert c['training']['kd_alpha'] == 0.3
        assert c['training']['kd_meta'] == load(root/f'{ds}.json')
        audit['runs'][key] = {k:c[k] for k in ('training','environment','source_commit','pickle_sha256','parameter_count')}
        row = dict(dataset=ds, seed=seed)
        for name, p in [('O2',base/key), ('KD',d)]:
            hist = load(p/'history.json')
            assert len(hist) == b['training']['epochs']
            best = load(p/'best_test_metrics.json')
            assert max(hist,key=lambda x:x['weighted_f1'])['epoch'] == best['epoch']
            row[name] = 100*best['weighted_f1']
            row[name+'_epoch'] = best['epoch']
            row[name+'_last10'] = 100*mean(x['weighted_f1'] for x in hist[-10:])
        row['delta'] = row['KD'] - row['O2']
        rows.append(row)
        print(row)
    for k in ('O2','KD','delta','O2_last10','KD_last10'):
        a = [r[k] for r in rows[-3:]]
        print(ds,k,mean(a),stdev(a))
with (out/'scores.csv').open('w') as f:
    writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
(out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
