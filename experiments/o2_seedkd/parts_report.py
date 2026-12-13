"""Audit the completed sweep; never publish raw checkpoints or predictions."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
from sklearn.metrics import f1_score

seeds = (0, 1, 42)
modes = ('K0','K1','K2','K3','K4','K5','K6T','K6N')
root = Path('report')
root.mkdir(exist_ok=True)


def read(path):
    return json.loads(path.read_text())


def write(name, rows):
    with (root / name).open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


assert Path('controller.log').read_text().strip() == 'complete'
assert Path('prepare.log').read_text().count('KL and gradients verified') == 2
manifest = Path('manifest.txt').read_text().splitlines()
for item in manifest:
    h,name=item.split()
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h
audit = dict(jobs=Path('jobs.txt').read_text().splitlines(), manifest=manifest, runs={})
rows, classes, stats = [], [], []
for ds in ('iemocap','meld'):
    for seed in seeds:
        key = f'{ds}_O2_seed{seed}'
        base = Path('base') / key
        ref = read(base/'config.json')
        labels = read(base/'best_test_predictions.json')['labels']
        for mode in modes:
            d = {'K0':base, 'K1':Path(f'source/s{seed}/runs')/key,
                 'K2':Path('source/multi/runs')/key}.get(mode,Path(mode)/'runs'/key)
            cfg = read(d/'config.json')
            for k in ('model','train_dialogue_ids','test_dialogue_ids','classes','source_sha256','pickle_sha256','parameter_count'):
                assert cfg[k]==ref[k], (key,k)
            for k,v in ref['training'].items():
                if k!='output':
                    assert cfg['training'][k]==v,(key,mode,k)
            if mode in modes[3:]:
                assert Path(f'logs/check_{mode}_{ds}_{seed}').read_text().strip()==f'runs/{key} verified'
                assert cfg['training']['kd_alpha']==(.1 if mode=='K3' else .3)
                meta = read(Path(mode)/f'{ds}.json')
                assert cfg['training']['kd_meta']==meta and meta['mode']==mode
                assert meta['cache']==hashlib.sha256((Path(mode)/f'{ds}.pt').read_bytes()).hexdigest()
                audit['runs'][mode+'_'+key]={k:cfg[k] for k in ('environment','training','source_commit','parameter_count','pickle_sha256')}
            hist=read(d/'history.json')
            assert len(hist)==ref['training']['epochs']
            best=max(hist,key=lambda x:x['weighted_f1'])
            assert read(d/'best_test_metrics.json')['epoch']==best['epoch']
            pred=read(d/'best_test_predictions.json')
            assert pred['labels']==labels
            f1=f1_score(labels,pred['predictions'],average='weighted')
            assert abs(f1-best['weighted_f1'])<1e-8
            rows.append(dict(dataset=ds,mode=mode,seed=seed,wf1=100*f1,epoch=best['epoch'],
                             last10=mean(r['weighted_f1'] for r in hist[-10:])*100))
            for label,val in zip(cfg['classes'],pred['class_f1']):
                classes.append(dict(dataset=ds,mode=mode,seed=seed,label=label,f1=val*100))
    for mode in modes:
        data=[r for r in rows if r['dataset']==ds and r['mode']==mode]
        scores=[r['wf1'] for r in data]
        stats.append(dict(dataset=ds,mode=mode,seed0=scores[0],seed1=scores[1],seed42=scores[2],
                          wf1=mean(scores),sd=stdev(scores),last10=mean(r['last10'] for r in data)))
        print(ds,mode,*[round(x,3) for x in list(stats[-1].values())[2:]])
write('scores.csv',rows)
write('summary.csv',stats)
write('classes.csv',classes)
(root/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
