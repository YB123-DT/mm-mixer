"""Compare single-student WF1 across prespecified teacher sets on MELD."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from sklearn.metrics import f1_score
import kd
from count_cache import GROUPS


def write(name, rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def evaluate(d,seed,subset):
    cfg=kd.read(d/'config.json')
    ref=kd.read(Path('base/meld_O2_seed0/config.json'))
    for k in ('model','parameter_count','source_sha256','test_dialogue_ids','train_dialogue_ids','pickle_sha256','classes'):
        assert cfg[k]==ref[k]
    args=cfg['training']
    assert args['seed']==seed
    for k,v in ref['training'].items():
        if k not in ('output','seed'):
            assert args[k]==v
    if subset:
        assert args['kd_alpha']==.3
        assert args['kd_meta']['teachers']=={str(i):hashes[i] for i in subset}
        assert args['kd_meta']['cache']==kd.digest(d.parents[1]/'meld.pt')
    hist=kd.read(d/'history.json')
    peak=max(hist,key=lambda r:r['weighted_f1'])
    assert len(hist)==args['epochs']==50
    pred=kd.read(d/'best_test_predictions.json')
    assert pred['labels']==labels
    assert peak['epoch']==kd.read(d/'best_test_metrics.json')['epoch']
    wf1=f1_score(labels,pred['predictions'],average='weighted')
    assert abs(peak['weighted_f1']-wf1)<1e-8
    audit['runs'][str(d)]={k:cfg[k] for k in ('training','environment','source_commit','pickle_sha256','parameter_count')}
    return dict(seed=seed,wf1=100*wf1,epoch=peak['epoch'],last10=100*mean(r['weighted_f1'] for r in hist[-10:]))


out=Path('report')
out.mkdir(exist_ok=True)
assert Path('students.log').read_text().strip().endswith('complete')
audit=dict(jobs=Path('jobs.txt').read_text().splitlines(),manifest=Path('manifest.txt').read_text().splitlines(),runs={})
assert len(audit['jobs'])==20
for line in audit['manifest']:
    h,p=line.split()
    assert kd.digest(p)==h
labels=kd.read(Path('base/meld_O2_seed0/best_test_predictions.json'))['labels']
hashes={s:kd.digest(Path(f'base/meld_O2_seed{s}/best_test.pt')) for s in GROUPS['T5']}
teachers=[evaluate(Path(f'base/meld_O2_seed{s}'),s,()) for s in hashes]
for s in (43,44):
    assert Path(f'logs/replay_{s}').read_text().strip()==f'{s} verified'
write('teachers.csv',teachers)
rows=[]
for name,subset in [('O2',()),('single',None),*GROUPS.items()]:
    for s in kd.SEEDS:
        used=(s,) if name=='single' else subset
        folder={'T3':'source/multi/runs','single':f'source/s{s}/runs','O2':'base'}.get(name,name+'/runs')
        if name in GROUPS and name!='T3':
            assert Path(f'logs/check_{name}_{s}').read_text().strip()==f'runs/meld_O2_seed{s} verified'
        data=evaluate(Path(folder)/f'meld_O2_seed{s}',s,used)
        rows.append(dict(group=name,count=len(used),teachers='+'.join(map(str,used)),**data))
    scores=[r['wf1'] for r in rows[-3:]]
    print(name,*[round(v,4) for v in scores+[mean(scores),stdev(scores)]])
write('scores.csv',rows)
summary=[]
for k in range(6):
    group=[r for r in rows if r['count']==k]
    by_seed=[mean(r['wf1'] for r in group if r['seed']==s) for s in kd.SEEDS]
    summary.append(dict(count=k,seed0=by_seed[0],seed1=by_seed[1],seed42=by_seed[2],
                        wf1=mean(by_seed),sd=stdev(by_seed),last10=mean(r['last10'] for r in group)))
    print(k,*[round(v,4) for v in list(summary[-1].values())[1:]])
write('summary.csv',summary)
(out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
