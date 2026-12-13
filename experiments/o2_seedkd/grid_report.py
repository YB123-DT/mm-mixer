"""Check each teacher, student and paired prediction before aggregation."""
import csv
from pathlib import Path
from statistics import mean, stdev
import json
from sklearn.metrics import f1_score
import kd


def write(name, rows):
    with (out/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def verify(path, ref):
    cfg=kd.read(path/'config.json')
    for k in ('model','classes','source_sha256','parameter_count','pickle_sha256','train_dialogue_ids','test_dialogue_ids'):
        assert cfg[k]==ref[k]
    for k,v in ref['training'].items():
        if k!='output':
            assert cfg['training'][k]==v
    history=kd.read(path/'history.json')
    assert len(history)==ref['training']['epochs']==kd.read(path/'status.json')['epochs']
    peak=max(history,key=lambda r:r['weighted_f1'])
    assert kd.read(path/'best_test_metrics.json')['epoch']==peak['epoch']
    pred=kd.read(path/'best_test_predictions.json')
    assert pred['labels']==labels
    f=f1_score(labels,pred['predictions'],average='weighted')
    assert abs(f-peak['weighted_f1'])<1e-8
    return 100*f,peak['epoch'],100*mean(r['weighted_f1'] for r in history[-10:]),pred['predictions']


from grid import GRID, BASE, DS, EXTEND, folder, reused

out=Path('report')
out.mkdir(exist_ok=True)
assert Path('controller.log').read_text().splitlines()[-1]=='complete'
labels=kd.read(Path(f'base/{DS}_O2_seed0/best_test_predictions.json'))['labels']
audit=dict(jobs=Path('jobs.txt').read_text().splitlines(),manifest=Path('manifest.txt').read_text().splitlines(),
           runs={},devices=Path('controller.log').read_text().splitlines()[2:-1])
assert sum(' train ' in r for r in audit['jobs'])==3*sum(not reused(name) for name in GRID)
for line in audit['manifest']:
    h,name=line.split()
    assert kd.digest(name)==h
rows,summary,classes=[],[],[]
source=kd.read(Path(f'original/{DS}.json'))
for name,(t,a) in GRID.items():
    d=folder(name)
    meta=kd.read(d/f'{DS}.json')
    assert meta['cache']==kd.digest(d/f'{DS}.pt')
    assert meta['teachers']==source['teachers']
    if name!=BASE:
        assert meta['temperature']==t and meta['alpha']==a
    for seed in kd.SEEDS:
        key=f'{DS}_O2_seed{seed}'
        path=d/'runs'/key
        ref=kd.read(Path('base')/key/'config.json')
        cfg=kd.read(path/'config.json')
        assert cfg['training']['kd_alpha']==a and cfg['training']['kd_meta']==meta
        logs=Path('previous/logs') if DS=='iemocap' and EXTEND and reused(name) else Path('logs')
        assert (logs/f'verify_{name}_{seed}').read_text().strip()==f'runs/{key} verified'
        score,epoch,last10,pred=verify(path,ref)
        audit['runs'][name+'_'+str(seed)]={k:cfg[k] for k in
            ('training','environment','source_commit','parameter_count','pickle_sha256')}
        rows.append(dict(T=t,alpha=a,seed=seed,wf1=score,epoch=epoch,last10=last10))
        for label,f in zip(cfg['classes'],f1_score(labels,pred,average=None)):
            classes.append(dict(T=t,alpha=a,seed=seed,label=label,f1=100*f))
    items=[r['wf1'] for r in rows[-3:]]
    summary.append(dict(T=t,alpha=a,seed0=items[0],seed1=items[1],seed42=items[2],
                        mean_wf1=mean(items),sd=stdev(items),last10=mean(r['last10'] for r in rows[-3:])))
    print(*[round(x,4) for x in list(summary[-1].values())])
write('scores.csv',rows)
write('classes.csv',classes)
write('summary.csv',summary)
(out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
