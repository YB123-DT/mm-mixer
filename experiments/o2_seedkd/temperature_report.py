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
    assert len(history)==100==kd.read(path/'status.json')['epochs']
    peak=max(history,key=lambda r:r['weighted_f1'])
    assert kd.read(path/'best_test_metrics.json')['epoch']==peak['epoch']
    pred=kd.read(path/'best_test_predictions.json')
    assert pred['labels']==labels
    f=f1_score(labels,pred['predictions'],average='weighted')
    assert abs(f-peak['weighted_f1'])<1e-8
    return 100*f,peak['epoch'],100*mean(r['weighted_f1'] for r in history[-10:]),pred['predictions']


out=Path('report')
out.mkdir(exist_ok=True)
assert Path('controller.log').read_text().splitlines()[-1]=='complete'
labels=kd.read(Path('base/iemocap_O2_seed0/best_test_predictions.json'))['labels']
targets=kd.read(Path('targets.json'))
audit=dict(jobs=Path('jobs.txt').read_text().splitlines(),manifest=Path('manifest.txt').read_text().splitlines(),
           targets=targets,runs={})
assert len(audit['jobs'])==12
for line in audit['manifest']:
    h,name=line.split()
    assert kd.digest(name)==h
rows,summary=[],[]
scores={}
for mode in targets:
    d={'D0':Path('prior/source/multi'),'D1':Path('prior/multi_retry/T3')}.get(mode,Path(mode))
    meta=kd.read(d/'iemocap.json')
    assert meta['cache']==kd.digest(d/'iemocap.pt')
    if mode not in ('D0','D1'):
        assert meta['mode']==mode and meta['stats']==targets[mode]
        assert Path(f'logs/check_{mode}').read_text().strip()=='iemocap passed'
    items=[]
    for seed in kd.SEEDS:
        key=f'iemocap_O2_seed{seed}'
        path=d/'runs'/key
        ref=kd.read(Path('base')/key/'config.json')
        cfg=kd.read(path/'config.json')
        assert cfg['training']['kd_alpha']==.3 and cfg['training']['kd_meta']==meta
        if mode not in ('D0','D1'):
            assert Path(f'logs/verify_{mode}_{seed}').read_text().strip()==f'runs/{key} verified'
        score,epoch,last10,_=verify(path,ref)
        audit['runs'][mode+'_'+str(seed)]={k:cfg[k] for k in
            ('training','environment','source_commit','parameter_count','pickle_sha256')}
        rows.append(dict(mode=mode,seed=seed,wf1=score,epoch=epoch,last10=last10))
        items.append(score)
    scores[mode]=items
    summary.append(dict(mode=mode,**targets[mode],seed0=items[0],seed1=items[1],seed42=items[2],
                        mean_wf1=mean(items),sd=stdev(items),last10=mean(r['last10'] for r in rows[-3:])))
    print(mode,*[round(x,4) for x in list(summary[-1].values())[5:]])
write('scores.csv',rows)
write('summary.csv',summary)
(out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
