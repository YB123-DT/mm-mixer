"""Check each teacher, student and paired prediction before aggregation."""
import csv
from pathlib import Path
from statistics import mean, stdev
import json
from sklearn.metrics import f1_score
from generations import GROUPS, first, train_seeds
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
labels=kd.read(Path('source/base/iemocap_O2_seed0/best_test_predictions.json'))['labels']
audit, rows, summary = {}, [], []
for g, seeds in GROUPS.items():
    root=Path('.')
    if Path('multi_retry').exists():
        root=Path('multi_retry' if not g.startswith('S') else ('retry' if g!='S0' else '.'))
    assert (root/'logs'/f'cache_{g}').read_text().strip().endswith('passed')
    manifest=(root/'manifest.txt').read_text().splitlines()
    for line in manifest:
        digest,name=line.split()
        assert kd.digest(root/name)==digest
    meta=kd.read(root/g/'iemocap.json')
    assert meta['cache']==kd.digest(root/g/'iemocap.pt')
    assert meta['teachers']=={str(s):kd.digest(first(g,s)/f'iemocap_O2_seed{s}'/'best_test.pt') for s in seeds}
    for s in train_seeds(g):
        key=f'iemocap_O2_seed{s}'
        dest=root/g/'runs'/key
        assert (root/'logs'/f'check_{g}_{s}').read_text().strip()==f'runs/{key} verified'
        cfg=kd.read(dest/'config.json')
        assert cfg['training']['kd_meta']==meta and cfg['training']['kd_alpha']==.3
        base=Path('source/base')/key
        ref=kd.read(base/'config.json')
        row=dict(group=g,teacher_count=len(seeds),seed=s)
        preds=[]
        for name,path in [('O2',base),('G1',first(g,s)/key),('G2',dest)]:
            row[name],row[name+'_epoch'],row[name+'_last10'],pred=verify(path,ref)
            preds.append(pred)
        row['delta']=row['G2']-row['G1']
        row['fixed']=sum(a!=y and b==y for a,b,y in zip(*preds[1:],labels))
        row['broken']=sum(a==y and b!=y for a,b,y in zip(*preds[1:],labels))
        rows.append(row)
        jobs=[l for l in (root/'jobs.txt').read_text().splitlines() if f' {g}_{s} ' in l]
        assert len(jobs)==1
        audit[g+'_'+str(s)]=dict(job=jobs[0],manifest=manifest,**{k:cfg[k] for k in
            ('training','environment','source_commit','parameter_count','pickle_sha256')})
for g in ['single','P01','P02','P12','pair_mean','T3']:
    subset=[r for r in rows if r['group']==g or (g=='single' and r['teacher_count']==1)
            or (g=='pair_mean' and r['teacher_count']==2)]
    result={'group':g}
    for k in ('G1','G2','delta','G1_last10','G2_last10'):
        a=[mean(r[k] for r in subset if r['seed']==s) for s in kd.SEEDS]
        result[k]=mean(a)
        if k in ('G1','G2'):
            result[k+'_sd']=stdev(a)
            result.update({k+'_'+str(s):v for s,v in zip(kd.SEEDS,a)})
    summary.append(result)
    print(g,*(round(v,3) for v in list(result.values())[1:]))
write('scores.csv',rows)
write('summary.csv',summary)
(out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
