"""Collate verified exploratory peaks and check exposure/teacher weights."""
import csv
import json
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(path.read_text())


def collect(ds, method, seed):
    baseline = Path('../O2_KDHigh_20261213', ds, 'T1_A1')
    job = Path(f'{ds}_{method}_{seed}') if method != 'E0' else baseline
    folder = Path('runs', f'{ds}_O2_seed{seed}')
    cfg = read(job/folder/'config.json')
    ref = read(baseline/folder/'config.json')
    for key in ['model','train_dialogue_ids','test_dialogue_ids','pickle_sha256','parameter_count']:
        assert cfg[key] == ref[key]
    args = cfg['training']
    for key in ['seed','epochs','lr','lr_scheduler','weight_decay','batch_size','kd_alpha']:
        assert args[key] == ref['training'][key]
    info = args['kd_meta']
    assert info['temperature'] == args['kd_alpha'] == 1 and info['cache'] == ref['training']['kd_meta']['cache']
    hist = read(job/folder/'history.json')
    assert len(hist) == args['epochs']
    best = max(hist, key=lambda r:r['weighted_f1'])
    assert best['epoch'] == read(job/folder/'best_test_metrics.json')['epoch']
    if method != 'E0':
        assert (job/'verified').exists() and info['method'] == method
        steps = np.loadtxt(job/'steps.csv',delimiter=',')
        if method == 'E1':
            weights = steps[:,1:]
            assert weights.min() >= -1e-8 and weights.max() <= 2/3+1e-8
            np.testing.assert_allclose(weights.sum(1),1)
            print(ds,seed,'mean weights',weights.mean(0),'mean TV from uniform',abs(weights-1/3).sum(1).mean()/2)
        else:
            expected = np.repeat([0,1,2],np.array([3,4,3])*len(steps)//10)
            np.testing.assert_array_equal(steps[:,1],expected if method=='E2' else expected[::-1])
    return [ds, method, seed, best['epoch'], 100*best['weighted_f1'], 100*best['accuracy']]


with open('peaks.csv','w') as f:
    writer = csv.writer(f,lineterminator='\n')
    writer.writerow(['dataset','method','seed','epoch','wf1','acc'])
    for dataset in ['iemocap','meld']:
        for m in ['E0','E1','E2','E3']:
            rows = [collect(dataset,m,s) for s in (0,1,42)]
            writer.writerows(rows)
            vals = np.array([r[4] for r in rows])
            print(dataset,m,vals.round(3),vals.mean(),vals.std(ddof=1))
