"""Independent CE training on fixed modality subsets, matching each TAV input width."""
import json
import os
import sys
from pathlib import Path
from statistics import mean, stdev
from .run import SEEDS, load, fit, score

ROOT = Path('/data2/yb/datasets/M3ED/official')
GROUPS = ('T1','TV1','TV4','A1','A4')


def train(group, seed):
    assert group in GROUPS and seed in SEEDS
    cfg = json.loads(Path(f'original/f{group[-1]}/config.json').read_text())
    assert (cfg['epochs'],cfg['batch_size'],cfg['lr'],cfg['dropout']) == (50,32,6.25e-5,.4)
    data = load(ROOT, ROOT/cfg['pickle'])
    dest = Path(f'{group}_{seed}')
    dest.mkdir()
    cfg.update(seed=seed, modalities=group[:-1], kd_weight=0, gpu=os.environ['CUDA_VISIBLE_DEVICES'])
    (dest/'config.json').write_text(json.dumps(cfg,indent=2))
    for split in data.values():
        for row in split.values():
            for x,m in zip(row,'TAV'):
                if m not in group:
                    x.zero_()
    curve = []
    def observe(net, epoch):
        curve.append(score(net,data['test'],'cuda')['wf1'])
    net = fit(data,None,seed,'cuda',50,dest,kd_weight=0.,epoch_hook=observe)
    val = json.loads((dest/'metrics.json').read_text())
    assert len(curve)==50 and curve[val['epoch']-1]==val['test']['wf1']
    assert score(net,data['test'],'cuda')==val['test']
    out = dict(seed=seed,epoch=val['epoch'],**val['test'],test_curve=curve,
               peak=max(curve),peak_epoch=curve.index(max(curve))+1)
    (dest/'summary.json').write_text(json.dumps(out,allow_nan=False))


def report():
    results = {}
    for g in GROUPS:
        rows = [json.loads(Path(f'{g}_{s}/summary.json').read_text()) for s in SEEDS]
        results[g] = dict(runs=rows)
        for field in ('wf1','peak','acc'):
            vals = [r[field] for r in rows]
            results[g][field] = dict(mean=mean(vals),sd=stdev(vals))
            print(g,field,*vals,mean(vals),stdev(vals))
    Path('audio.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='report':
        report()
    else:
        train(sys.argv[1],int(sys.argv[2]))
