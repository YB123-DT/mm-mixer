"""Exploratory test-peak replay. Never feed test scores back into optimization."""
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, stdev
import sys
import torch
from .run import load, fit, cache, score, SEEDS
from .weight import WEIGHTS, restore, read, folder

ENDPOINTS = os.getenv("ENDPOINTS_ONLY") == "1"


def replay(data, target, cfg, w, seed):
    dest = Path(f'peak{w}_{seed}')
    dest.mkdir()
    (dest/'config.json').write_text(json.dumps(dict(cfg,seed=seed,kd_weight=w,
        gpu=os.environ['CUDA_VISIBLE_DEVICES'],diagnostic='test_peak'),indent=2))
    curve = []
    def observe(net,epoch):
        metrics = score(net,data['test'],'cuda')
        if not curve or metrics['wf1']>max(r['wf1'] for r in curve):
            torch.save(net.state_dict(),dest/'test_peak.pt')
        curve.append(metrics)
        print('test',epoch,metrics['wf1'],flush=True)
    model = fit(data,target if w else None,seed,'cuda',50,dest,kd_weight=w,epoch_hook=observe)
    val = read(dest/'metrics.json')
    assert len(curve)==50 and curve[val['epoch']-1]==val['test']
    i = max(range(50),key=lambda j:curve[j]['wf1'])
    model.load_state_dict(torch.load(dest/'test_peak.pt',map_location='cpu',weights_only=True),strict=True)
    assert score(model,data['test'],'cuda')==curve[i]
    if ENDPOINTS:
        old = read(folder(w,seed)/'metrics.json')
        ref = dict(epoch=old['epoch'],wf1=old['test']['wf1'])
    else:
        ref = next(r for row in read(Path('previous/results.json'))['rows'] if row['weight']==w
                   for r in row['runs'] if r['seed']==seed)
    audit = dict(seed=seed,epoch=i+1,**curve[i],val_epoch=val['epoch'],val_selected=val['test']['wf1'],
                 reproduced=val['epoch']==ref['epoch'] and val['test']['wf1']==ref['wf1'],
                 test_curve=[v['wf1'] for v in curve])
    (dest/'verified.json').write_text(json.dumps(audit))


def report():
    summary = []
    for w in ((0.,1.) if ENDPOINTS else WEIGHTS):
        runs = [read(Path(f'peak{w}_{s}/verified.json')) for s in SEEDS]
        vals = [r['wf1'] for r in runs]
        summary.append(dict(weight=w,runs=runs,mean=mean(vals),sd=stdev(vals),
                            acc=mean(r['acc'] for r in runs),val_selected=mean(r['val_selected'] for r in runs)))
        print(w,vals,mean(vals),stdev(vals),[r['epoch'] for r in runs],[r['reproduced'] for r in runs])
    Path('peaks.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='report':
        report()
    else:
        cfg = read(Path('original/config.json'))
        root = Path('/data2/yb/datasets/M3ED/official')
        data = load(root,root/cfg['pickle'])
        target = cache([restore(0.,s) for s in SEEDS],data['train'],'cuda')
        q = torch.cat(list(target.values()),dim=1)
        cfg['target_sha256'] = hashlib.sha256(q.numpy().tobytes()).hexdigest()
        assert q.shape == (3,17427,7)
        torch.testing.assert_close(q.sum(-1),torch.ones_like(q[:,:,0]))
        if not ENDPOINTS:
            assert cfg['target_sha256']==read(Path('previous/w0.1_0/config.json'))['target_sha256']
        for token in sys.argv[1:]:
            w,s = token.split('_')
            replay(data,target,cfg,float(w),int(s))
