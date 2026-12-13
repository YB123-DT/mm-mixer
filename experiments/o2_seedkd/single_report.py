"""Paired sample-level analysis, with actual utterance predictions kept private."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import f1_score


def read(path):
    return json.loads(path.read_text())


def save(name, rows):
    with (out / (name + '.csv')).open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def compare(group, mask):
    by = []
    for i, seed in enumerate(seeds):
        a, b, c = correct[:, i, mask]
        by.append(dict(dataset=ds, group=group, seed=seed, n=int(mask.sum()),
                       single_fix=int((~a & b).sum()), multi_fix=int((~a & c).sum()),
                       both_fix=int((~a & b & c).sum()), single_only_fix=int((~a & b & ~c).sum()),
                       multi_only_fix=int((~a & ~b & c).sum()), single_harm=int((a & ~b).sum()),
                       multi_harm=int((a & ~c).sum()), multi_gain_vs_single=int((~b & c).sum()),
                       multi_loss_vs_single=int((b & ~c).sum())))
    flips.extend(by)
    if group in ('all','agree','disagree'):
        print(ds, group, int(mask.sum()), {k:sum(r[k] for r in by) for k in list(by[0])[4:]})


out = Path('report')
out.mkdir(exist_ok=True)
assert Path('controller.log').read_text().strip() == 'complete'
seeds = (0, 1, 42)
rows, flips, records, classes = [], [], {}, []
for ds in ('iemocap','meld'):
    models = []
    for seed in seeds:
        key = f'{ds}_O2_seed{seed}'
        single = Path(f's{seed}')
        assert (single/f'logs/check_{ds}_{seed}').read_text().strip() == f'runs/{key} verified'
        paths = [Path('base')/key, single/'runs'/key, Path('multi/runs')/key]
        cfg, one, many = [read(d/'config.json') for d in paths]
        for k in ('model','classes','parameter_count','source_sha256','pickle_sha256','train_dialogue_ids','test_dialogue_ids'):
            assert cfg[k] == one[k] == many[k]
        for k,v in cfg['training'].items():
            if k != 'output':
                assert one['training'][k] == many['training'][k] == v
        assert one['training']['kd_alpha'] == many['training']['kd_alpha'] == 0.3
        teachers = one['training']['kd_meta']['teachers']
        assert teachers == {str(seed):hashlib.sha256((paths[0]/'best_test.pt').read_bytes()).hexdigest()}
        assert many['training']['kd_meta']['teachers'][str(seed)] == teachers[str(seed)]
        assert len(many['training']['kd_meta']['teachers']) == 3
        records[key] = {k:one[k] for k in ('training','environment','source_commit','pickle_sha256')}
        row = dict(dataset=ds, seed=seed)
        outputs = []
        for name,d in zip(('O2','single','multi'),paths):
            saved = read(d/'best_test_predictions.json')
            if not models and not outputs:
                y = np.array(saved['labels'])
                ids = cfg['test_dialogue_ids']
            assert ids == cfg['test_dialogue_ids'] and np.array_equal(y,saved['labels'])
            pred = np.array(saved['predictions'])
            outputs.append(pred)
            hist = read(d/'history.json')
            assert len(hist) == cfg['training']['epochs']
            peak = max(hist,key=lambda r:r['weighted_f1'])
            assert peak['epoch'] == read(d/'best_test_metrics.json')['epoch']
            val = f1_score(y,pred,average='weighted')
            assert abs(val-peak['weighted_f1']) < 1e-9
            for cls, f1 in zip(cfg['classes'], f1_score(y,pred,average=None,labels=range(len(cfg['classes'])))):
                classes.append(dict(dataset=ds,seed=seed,model=name,label=cls,f1=100*f1,
                                    wf1_points=100*f1*np.mean(y==cfg['classes'].index(cls))))
            row[name] = val*100
            row[name+'_epoch'] = peak['epoch']
            row[name+'_last10'] = mean(x['weighted_f1'] for x in hist[-10:])*100
        rows.append(row)
        models.append(outputs)
    stack = np.stack(models,axis=1)
    correct = stack == y
    agree = np.all(stack[0] == stack[0,0], axis=0)
    compare('all', np.ones(len(y),dtype=bool))
    compare('agree', agree)
    compare('disagree', ~agree)
    for count in range(4):
        compare(f'{count}_teachers_correct',correct[0].sum(0)==count)
    for c, name in enumerate(cfg['classes']):
        compare(name, y==c)
    for name in ('O2','single','multi','single_last10','multi_last10'):
        values = [r[name] for r in rows[-3:]]
        print(name,values,mean(values),stdev(values))
save('scores',rows)
save('flips',flips)
save('classes',classes)
(out/'audit.json').write_text(json.dumps(dict(runs=records, jobs=Path('jobs.txt').read_text().splitlines(),
    manifest=Path('manifest.txt').read_text().splitlines()),indent=2)+'\n')
