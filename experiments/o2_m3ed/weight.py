"""Single-factor CE/KD weight ablation on M3ED set 1 at T=1."""
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, stdev
import sys

import torch
from .run import O2, SEEDS, cache, fit, load, score

WEIGHTS = (0.,.1,.3,.5,.7,1.)
BASE = Path('original')


def folder(w,s):
    if w in (0.,1.):
        return BASE / (('ce_' if w==0 else 'kd_')+str(s))
    return Path(f'w{w}_{s}')


def read(p):
    return json.loads(p.read_text())


def restore(w,s):
    d = folder(w,s)
    net = O2('m3ed_is10' if read(BASE/'config.json')['pickle'].startswith('AIS10') else 'm3ed').cuda()
    net.load_state_dict(torch.load(d/'best.pt',map_location='cpu',weights_only=True),strict=True)
    net.eval()
    net.requires_grad_(False)
    return net


def validation(w,s):
    r = read(folder(w,s)/'metrics.json')
    assert r['seed']==s and r['selection']=='val_wf1' and len(r['val'])==50
    values = [m['wf1'] for m in r['val']]
    assert r['epoch']==values.index(max(values))+1
    return dict(seed=s,epoch=r['epoch'],val=max(values))


def report(data):
    rows = []
    for w in WEIGHTS:
        runs = [validation(w,s) for s in SEEDS]
        rows.append(dict(weight=w,runs=runs,mean_val=mean(r['val'] for r in runs)))
    winner = max(rows,key=lambda row:row['mean_val'])['weight']
    Path('selection.json').write_text(json.dumps(dict(winner=winner,rows=rows),indent=2))
    print('Frozen validation choice',winner)
    for row in rows:
        w = row['weight']
        for r in row['runs']:
            s = r['seed']
            m = restore(w,s)
            assert score(m,data['val'],'cuda')['wf1']==r['val']
            test = score(m,data['test'],'cuda')
            if w in (0.,1.):
                assert test==read(folder(w,s)/'metrics.json')['test']
            r.update(test)
        for k in ('wf1','acc'):
            x = [r[k] for r in row['runs']]
            row[k] = dict(mean=mean(x),sd=stdev(x))
        print(w,row['mean_val'],row['wf1'],row['acc'])
    Path('results.json').write_text(json.dumps(dict(winner=winner,rows=rows),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    cfg = read(BASE/'config.json')
    assert (cfg['lr'],cfg['batch_size'],cfg['epochs'],cfg['dropout'],cfg['temperature'])==(6.25e-5,32,50,.4,1.)
    root = Path('/data2/yb/datasets/M3ED/official')
    data = load(root,root/cfg['pickle'])
    if sys.argv[1]=='report':
        report(data)
    else:
        data.pop('test')
        target = cache([restore(0.,s) for s in SEEDS],data['train'],'cuda')
        q = torch.cat(list(target.values()),dim=1)
        assert q.shape==(3,17427,7)
        torch.testing.assert_close(q.sum(-1),torch.ones_like(q[:,:,0]))
        for token in sys.argv[1:]:
            a,b = token.split('_')
            w,s = float(a),int(b)
            assert w in WEIGHTS[1:-1] and s in SEEDS
            d = folder(w,s)
            d.mkdir()
            cfg.update(seed=s,kd_weight=w,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                       target_sha256=hashlib.sha256(q.numpy().tobytes()).hexdigest())
            (d/'config.json').write_text(json.dumps(cfg,indent=2))
            fit(data,target,s,'cuda',50,d,kd_weight=w,evaluate_test=False)
