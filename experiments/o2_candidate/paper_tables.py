"""Regenerate main-table metrics from the archived O2 runs and causal replays.

Run results/o2_shift/export_causal.py in the baseline environment first.
Pass its JSON and the CDCP causal_20261211 directory as positional arguments.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

root = Path('results')
replays = json.loads(Path(sys.argv[1]).read_text())
m3 = json.loads((root / 'o2_m3ed/summary.json').read_text())
seeds = [0, 1, 42]
report = {}


def rows(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


for ds in ['iemocap', 'meld', 'm3ed']:
    scores = {}
    if ds == 'm3ed':
        names = 'Happy Neutral Sad Disgust Anger Fear Surprise'.split()
        for model in ['css', 'sdt', 'cdcp', 'f4/kd']:
            runs = sorted(m3[model]['runs'], key=lambda x: x['seed'])
            assert [r['seed'] for r in runs] == seeds
            scores[model] = [r['class_f1'] + [r['acc'], r['wf1']] for r in runs]
    else:
        info = [r for r in rows('o2_kd_extended/pure/class_delta.csv') if r['dataset'] == ds]
        names = [r['label'] for r in info]
        counts = [int(r['test_n']) for r in info]
        replay = {r['model']: (r['labels'], r['predictions']) for r in replays if r['dataset'] == ds}
        with np.load(Path(sys.argv[2]) / ds.upper() / 'official_best_evaluation.npz') as data:
            replay['cdcp'] = data['labels'], data['preds']
        for model in ['css', 'sdt', 'cdcp']:
            y, p = map(np.ravel, replay[model])
            assert np.array_equal(np.bincount(y), counts)
            f = 200 * np.bincount(y[y == p], minlength=len(counts)) / (counts + np.bincount(p, minlength=len(counts)))
            metrics = [100 * np.mean(y == p), np.average(f, weights=counts)]
            source = 'cdcp' if model == 'cdcp' else 'css_sdt'
            ref, = [r for r in rows(f'o2_shift/{source}.csv') if r['dataset'] == ds
                    and r.get('model', 'cdcp') == model and r.get('protocol', 'causal_peak') == 'causal_peak']
            assert np.allclose(metrics, [float(ref[k]) for k in ['acc', 'wf1']], atol=.00006, rtol=0)
            scores[model] = [[*f, *metrics]]
        scores['kd'] = []
        for seed in seeds:
            ref, = [r for r in rows('o2_candidate/peaks.csv') if r['dataset'] == ds
                    and r['mode'] == 'K1' and int(r['seed']) == seed]
            by_class = {r['label']: float(r['f1']) for r in rows(f'o2_kd_extended/{ds}/classes.csv')
                        if float(r['T']) == float(r['alpha']) == 1 and int(r['seed']) == seed}
            f = [by_class[k] for k in names]
            assert abs(np.average(f, weights=counts) - float(ref['wf1'])) < 1e-7
            scores['kd'].append(f + [float(ref['acc']), float(ref['wf1'])])
    means = np.stack([np.mean(v, axis=0) for v in scores.values()])
    best = np.argmax(means[:-1, -1])
    competitor = list(scores)[best]
    entry = report[ds] = dict(columns=names + ['ACC', 'WF1'], scores=scores, seed_order_for_triples=seeds,
                              competitor=competitor, gain=means[-1,-1] - means[best,-1], paired_test=None)
    if len(scores[competitor]) == len(seeds):
        a, b = [np.array(v)[:, -1] for v in (list(scores.values())[-1], scores[competitor])]
        t = ttest_rel(a, b, alternative='two-sided')
        entry['paired_test'] = dict(t=float(t.statistic), df=len(a)-1, p=float(t.pvalue), differences=(a-b).tolist())
    print(ds, entry['gain'], entry['paired_test'])
    for model, mean in zip(scores, means):
        print(model, mean.round(2))

(root / 'o2_candidate/main_tables.json').write_text(json.dumps(report, indent=2) + '\n')
