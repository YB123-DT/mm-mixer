"""Recompute development metrics, paired dialogue uncertainty, and all selected epochs."""
from pathlib import Path
import csv
import sys
import numpy as np
import torch
from sklearn.metrics import f1_score
from folds import config, reference, read, sha256, SEEDS


def score(cm):
    true = cm.sum(-1)
    pred = cm.sum(-2)
    f1 = 2*cm.diagonal(axis1=-2, axis2=-1) / (true+pred).clip(min=1)
    return 100 * ((f1*true).sum(-1) / true.sum(-1)).mean(-1)


def verify(folder, f, seed, mode):
    cfg = config(f, seed)
    baseline = reference(f, seed)
    if mode == 'ce':
        path = baseline
        target = ''
    else:
        path = Path(folder)/f'cv{f}_{mode}_{seed}'
        stamp = read(path/'verified.json')
        alt = read(path/'config.json')
        for k in ('model', 'pickle_sha256', 'classes', 'train_dialogue_ids', 'dev_dialogue_ids', 'selection'):
            assert cfg[k] == alt[k]
        for key in ('seed','batch_size','epochs','weight_decay','lr','lr_scheduler'):
            assert cfg['training'][key] == alt['training'][key]
        target = sha256((Path(folder)/f'cv{f}_{mode}.pt').read_bytes()).hexdigest()
        assert target == alt['training']['target_sha256'] == stamp['target']
        assert seed == stamp['seed'] and mode == stamp['mode'] and f == stamp['fold']
    pred = read(path/'best_dev_predictions.json')
    hist = read(path/'history.json')
    assert len(hist) == 100
    best = max(hist, key=lambda a:a['weighted_f1'])
    assert best['epoch'] == read(path/'best_dev_metrics.json')['epoch']
    wf1 = 100*f1_score(pred['labels'], pred['predictions'], average='weighted')
    assert abs(100*best['weighted_f1']-wf1)<1e-6
    if mode != 'ce':
        assert abs(stamp['wf1'] - wf1) < 1e-6 and stamp['epoch'] == best['epoch']
    return pred, [mode, f, seed, best['epoch'], wf1, pred['accuracy']*100, target]


def export(groups):
    locations = {'ce': None}
    for folder in groups:
        with open(Path(folder)/'runs.csv') as f:
            rows = list(csv.DictReader(f))
        for mode in sorted(set(r['mode'] for r in rows)):
            assert mode not in locations and sum(r['mode']==mode for r in rows)==12
            locations[mode] = folder
    assert 'mean' in locations
    rng = np.random.default_rng(20261215)
    data = torch.load('iemocap.bundle', weights_only=False)
    spans = dict(zip(data['keys'], torch.arange(len(data['y'])).split(data['lengths'])))
    boot = {m:[] for m in locations}
    values = {m:[] for m in locations}
    with open('cv_runs.csv','w') as output:
        out = csv.writer(output, lineterminator='\n')
        out.writerow('mode fold seed epoch wf1 acc target_hash'.split())
        for f in range(1,5):
            cfg = config(f, 0)
            ys = [data['y'][spans[k]].numpy() for k in cfg['dev_dialogue_ids']]
            y = np.concatenate(ys)
            starts = np.cumsum([0]+[len(r) for r in ys[:-1]])
            n, c = len(ys), len(cfg['classes'])
            weights = rng.multinomial(n, np.full(n, 1/n), size=3000)
            for mode, folder in locations.items():
                matrices, scores = [], []
                for seed in SEEDS:
                    pred, row = verify(folder, f, seed, mode)
                    out.writerow(row)
                    assert np.array_equal(pred['labels'], y)
                    cm = np.add.reduceat(np.eye(c*c)[c*y+pred['predictions']], starts, axis=0)
                    matrices.append(cm)
                    scores.append(row[4])
                cm = np.stack(matrices, axis=1).reshape(n,-1)
                z = (weights@cm).reshape(-1,3,c,c)
                boot[mode].append(score(z))
                values[mode].append(scores)
    with open('cv_summary.csv','w') as dest:
        out = csv.writer(dest, lineterminator='\n')
        out.writerow('mode wf1 gain folds_won paired_wins ci_low ci_high fold1 fold2 fold3 fold4 seed0 seed1 seed42'.split())
        for mode in locations:
            v = np.array(values[mode])
            d = v - values['mean']
            diffs = (np.array(boot[mode])-boot['mean']).mean(0)
            line = [v.mean(), d.mean(), (d.mean(1)>0).sum(), (d>0).sum(),
                    *np.percentile(diffs, [2.5, 97.5]), *v.mean(1), *v.mean(0)]
            out.writerow([mode, *np.round(line, 5)])
            print(mode, *np.round(line[:6],3), flush=True)


if __name__ == '__main__':
    export(sys.argv[1:])
