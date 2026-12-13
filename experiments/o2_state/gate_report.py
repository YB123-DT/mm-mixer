"""Compare W4 with W2 and O2 on identical held-out utterances."""
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np
from paired import metrics as batch_f1
from report import HERE, ROOT, cases, metrics, read, write, summarize


def score(root, old, ds, seed):
    key = f'{ds}_O2_seed{seed}'
    dest = root/'runs/W4'/key
    cfg = read(dest/'config.json')
    original = ROOT/'dialogue_css_block_order_20261211/runs'/key
    w2 = old/'runs/W2'/key
    assert cfg['parameter_count']-read(w2/'config.json')['parameter_count']==1538
    rows = {(r['dialogue_id'],int(r['utterance_index'])):r for r in cases if r['dataset']==ds}
    order = {str(d):i for i,d in enumerate(cfg['test_dialogue_ids'])}
    keys = sorted(rows,key=lambda k:(order[k[0]],k[1]))
    y = [int(rows[k]['label']) for k in keys]
    audit = read(dest/'audit.json')
    gate = read(dest/'gate.json')
    assert gate['full']==audit['full']
    checks, _ = summarize(root,ds,seed,'W4')
    assert f"{key} verified" in (root/'logs'/f'gate_{ds}').read_text()
    assert (root/'logs'/f'check_W4_{ds}_{seed}').read_text().strip().endswith('verified')
    methods = {mode:gate[mode] for mode in ('full','equal','fixed')}
    methods.update({k:audit[k] for k in ('no_events','no_state')})
    results, weights, grouped = [],[],{}
    for name,path in [('O2',original),('W2',w2)]:
        ref = read(path/'best_test_predictions.json')
        assert ref['labels']==y
        methods[name]=ref['predictions']
    n,c = len(order),len(cfg['classes'])
    ids = np.array([order[d] for d,t in keys])
    draws = np.random.default_rng(2025).multinomial(n,np.ones(n)/n,2000)
    for name,p in methods.items():
        row = metrics(ds,seed,rows,keys,y,p,cfg['classes'])
        extra = {}
        if name in ('full','W2','O2'):
            path = {'full':dest, 'W2':w2,'O2':original}[name]
            peak = read(path/'best_test_metrics.json')
            assert abs(100*peak['weighted_f1']-row['wf1'])<1e-7
            extra=dict(epoch=peak['epoch'],last10=mean(r['weighted_f1']*100 for r in read(path/'history.json')[-10:]))
        results.append(dict(dataset=ds,seed=seed,mode=name,epoch=extra.get('epoch',''),
                            last10=extra.get('last10',''),**{k:row[k] for k in ('wf1','acc','shift_acc','stay_acc','her')},
                            changes=sum(a!=b for a,b in zip(p,gate['full']))))
        bins = (ids*c + y)*c+p
        counts=np.bincount(bins,minlength=n*c*c).reshape(n,c*c)
        grouped[name]=batch_f1((draws@counts).reshape(-1,c,c))
    for i in range(2):
        for j,m in enumerate('TAV'):
            all_,shift,stay = (g[j] for g in gate['state_share'][i])
            weights.append(dict(dataset=ds,seed=seed,layer=i+1,modality=m,train=gate['fixed_share'][i][j],
                                test=all_,shift=shift,stay=stay,difference=shift-stay))
    return results,weights,grouped


if __name__=='__main__':
    root,old=map(Path,sys.argv[1:3])
    assert (root/'controller.log').read_text().strip()=='complete'
    assert (root/'check.log').read_text().strip()=='verified'
    for line in (root/'manifest.txt').read_text().splitlines():
        digest,name=line.split()
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest
    out=ROOT/'o2_gate'
    out.mkdir(exist_ok=True)
    scores,shares,summary,audit=[],[],[],{}
    for ds in ('iemocap','meld'):
        runs=[]
        for seed in (0,1,42):
            s,g,boot=score(root,old,ds,seed)
            scores.extend(s)
            shares.extend(g)
            runs.append(boot)
            path=root/'runs/W4'/f'{ds}_O2_seed{seed}'
            cfg=read(path/'config.json')
            record={k:cfg[k] for k in ('environment','source_commit','training','parameter_count','pickle_sha256')}
            record['hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(path.glob('*.json'))}
            audit[path.name]=record
        for mode in runs[0]:
            group=[r for r in scores if r['dataset']==ds and r['mode']==mode]
            diff=np.mean([b['full']-b[mode] for b in runs],axis=0)
            low,high=np.percentile(diff,[2.5,97.5])
            summary.append(dict(dataset=ds,mode=mode,**{k:mean(r[k] for r in group) if group[0][k]!='' else ''
                    for k in ('wf1','acc','shift_acc','stay_acc','her','last10','changes')},
                    W4_minus_mode_low=low,W4_minus_mode_high=high))
    write(out/'scores.csv',scores)
    write(out/'state_share.csv',shares)
    write(out/'summary.csv',summary)
    (out/'audit.json').write_text(json.dumps(dict(jobs=(root/'jobs.txt').read_text().splitlines(),
        manifest=(root/'manifest.txt').read_text().splitlines(),runs=audit),indent=2)+'\n')
