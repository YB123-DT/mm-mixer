"""Run on biggpu inside O2_MassHigh_20261216 after all verified markers exist."""
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def row(ds, i, seed):
    m3 = ds == 'f4'
    job = f'{ds}_mass{i}_{seed}'
    if i == 0:
        d = (Path('../O2_M3ED_20261213/f4')/f'kd_{seed}' if m3 else
             Path('../O2_KDHigh_20261213')/ds/'T1_A1')
    else:
        d = Path('../O2_ViewFactor_20261215')/f'{ds}_mass_{seed}' if i==5 else (Path("../O2_MassGrid_20261216")/job if i<5 else Path(job))
        if not (d/'verified').is_file():
            return
    start = d
    if not m3:
        d = d/'runs'/f'{ds}_O2_seed{seed}'
    config = (d.parent if m3 and not i else d)/'config.json'
    cfg = read(config)
    v = None
    if m3:
        rec = read(d/'metrics.json')
        assert rec['seed']==seed and len(rec['val'])==50 and rec['selection']=='val_wf1'
        epoch = rec['epoch']
        v = max(x['wf1'] for x in rec['val'])
        assert rec['val'][epoch-1]['wf1']==v
        test = rec['test']
        wf, acc, classes = test['wf1'], test['acc'], test['class_f1']
        checkpoint = d/'best.pt'
        if i:
            assert read(d/'verified.json')['val_selected']==wf
        if i not in (0,5):
            assert cfg['transfer']['tv_alpha']==i/10
        feature = cfg['sha256']
    else:
        hist = read(d/'history.json')
        if not i and not (d/'best_test_metrics.json').exists():
            return
        test = read(d/'best_test_metrics.json')
        epoch = test['epoch']
        assert len(hist)==(100 if ds=='iemocap' else 50)
        assert max(x['weighted_f1'] for x in hist)==test['weighted_f1']==hist[epoch-1]['weighted_f1']
        wf,acc=100*test['weighted_f1'],100*test['accuracy']
        classes=[100*x for x in test['class_f1']]
        checkpoint=d/'best_test.pt'
        if i not in (0,5):
            assert read(start/f'{ds}.json')['tv_alpha']==i/10
        feature=cfg['pickle_sha256']
    return dict(dataset=ds,alpha=i/10,seed=seed,epoch=epoch,val_wf1=v,wf1=wf,acc=acc,
                macro=mean(classes),class_f1=classes,path=str(d),feature_sha256=feature,
                config_sha256=sha(config),checkpoint_sha256=sha(checkpoint))


rows=[]
for ds in ['iemocap','meld','f4']:
    for i in (*range(6),6,8,10):
        group=[r for seed in (0,1,42) if (r:=row(ds,i,seed))]
        rows.extend(group)
        if group:
            scores=[x['wf1'] for x in group]
            print(ds,i,len(group),*[round(v,3) for v in scores],'avg',round(mean(scores),3),
                  'sd',round(stdev(scores),3) if len(group)>1 else None,
                  'val',round(mean(r['val_wf1'] for r in group),3) if ds=='f4' else '-')
    assert len({r['feature_sha256'] for r in rows if r['dataset']==ds})==1
if len(rows)==81:
    Path('records.json').write_text(json.dumps(rows,indent=2)+'\n')
