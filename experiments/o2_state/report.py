"""Recompute the transition cohorts, source comparisons and forecast controls."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'results/o2_shift'))
from history_score import ROOT, cases, metrics, read


def summarize(root, ds, seed, variant=None):
    key = f'{ds}_O2_seed{seed}'
    orig = ROOT/'dialogue_css_block_order_20261211/runs'/key
    run = root/'runs'/key
    if variant:
        run = root/'runs'/variant/key
    cfg = read(run/'config.json')
    baseline = read(orig/'config.json')
    for field in ('model','train_dialogue_ids','test_dialogue_ids','source_sha256','pickle_sha256'):
        assert cfg[field] == baseline[field]
    order = {str(d):i for i,d in enumerate(cfg['test_dialogue_ids'])}
    rows = {(r['dialogue_id'],int(r['utterance_index'])):r for r in cases if r['dataset']==ds}
    keys = sorted(rows,key=lambda k:(order[k[0]],k[1]))
    index = {k:i for i,k in enumerate(keys)}
    prev = [index[d,int(rows[d,t]['previous_same'])] if rows[d,t]['previous_same'] else -1 for d,t in keys]
    y = [int(rows[k]['label']) for k in keys]
    checks = read(run/'audit.json')
    assert checks['has'] == [j>=0 for j in prev]
    assert checks['between'] == [0<=j<i-1 for i,j in enumerate(prev)]
    assert all(checks['repeat'][i]==checks['full'][j] for i,j in enumerate(prev) if j>=0)
    result, forecast = [], []
    ablation = 'no_state' if variant else 'no_correction'
    for mode in ('O2','full','no_events',ablation):
        path = orig if mode=='O2' else run
        saved = read(path/'best_test_predictions.json')
        assert saved['labels']==y
        p = saved['predictions'] if mode=='O2' else checks[mode]
        row = metrics(ds,seed,rows,keys,y,p,cfg['classes'])
        history = read(path/'history.json')
        best = max(history,key=lambda r:r['weighted_f1'])
        assert len(history)==cfg['training']['epochs']
        assert abs(best['weighted_f1']-saved['weighted_f1'])<1e-8
        if mode in ('full','O2'):
            assert abs(row['wf1']-100*best['weighted_f1'])<1e-8
        extra = {}
        if variant:
            assert checks['full'] == read(run/'best_test_predictions.json')['predictions']
            first = [i for i,j in enumerate(prev) if j < 0]
            extra = dict(variant=variant, first_acc=100*mean(p[i]==y[i] for i in first),
                         params=read(path/'config.json')['parameter_count'])
        result.append(dict(**extra,dataset=ds,seed=seed,mode=mode,epoch=best['epoch'],
                           **{k:row[k] for k in ('wf1','acc','shift_acc','stay_acc','her')},
                           last10=100*mean(r['weighted_f1'] for r in history[-10:]) if mode in ('full','O2') else '',
                           changes=sum(a!=b for a,b in zip(p,checks['full']))))
    for subset in ('has','between'):
        ids = [i for i,flag in enumerate(checks[subset]) if flag]
        for mode in ('prior','prior_no_events','repeat'):
            p = checks[mode]
            forecast.append(dict(**(dict(variant=variant) if variant else {}),dataset=ds,seed=seed,subset=subset,mode=mode,n=len(ids),
                                 accuracy=100*mean(p[i]==y[i] for i in ids),
                                 shift_acc=100*mean(p[i]==y[i] for i in ids if y[prev[i]]!=y[i]),
                                 stay_acc=100*mean(p[i]==y[i] for i in ids if y[prev[i]]==y[i])))
    return result, forecast


def write(path, rows):
    with path.open('w',newline='') as f:
        writer = csv.DictWriter(f,rows[0],lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(v,5) if isinstance(v,float) else v for k,v in row.items()})


if __name__=='__main__':
    root = Path(sys.argv[1])
    out = ROOT/'o2_state'
    out.mkdir(exist_ok=True)
    for line in (root/'manifest.txt').read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest
    scores, forecast, audit = [],[],{}
    for ds in ('iemocap','meld'):
        for seed in (0,1,42):
            key = f'{ds}_O2_seed{seed}'
            run = root/'runs'/key
            cfg = read(run/'config.json')
            assert f'runs/{key} ' in (root/'logs'/f'verify_{ds}').read_text()
            result, prior = summarize(root,ds,seed)
            scores.extend(result)
            forecast.extend(prior)
            audit[key] = {k:cfg[k] for k in ('environment','source_commit','training','parameter_count','pickle_sha256')}
            audit[key]['hashes'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in run.glob('*.json')}
    write(out/'scores.csv',scores)
    write(out/'forecast.csv',forecast)
    (out/'audit.json').write_text(json.dumps(dict(jobs=(root/'jobs.txt').read_text().splitlines(),
        manifest=(root/'manifest.txt').read_text().splitlines(),runs=audit),indent=2)+'\n')
