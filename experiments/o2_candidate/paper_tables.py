"""Regenerate main-table metrics from the archived O2 runs and causal replays.

Pass the CDCP causal_20261211 directory as the sole positional argument.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel, ttest_ind

root = Path('results')
legacy = json.loads((root / 'o2_candidate/legacy_matrices.json').read_text())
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
        for model, records in legacy[ds].items():
            assert len(records) == 3
            scores[model] = []
            for matrix in records.values():
                cm = np.array(matrix)
                assert np.array_equal(cm.sum(1), counts)
                f = 200 * cm.diagonal() / (cm.sum(0) + cm.sum(1))
                scores[model].append([*f, 100 * cm.trace() / cm.sum(), np.average(f, weights=counts)])
        with np.load(Path(sys.argv[1]) / ds.upper() / 'official_best_evaluation.npz') as data:
            y, p = data['labels'].ravel(), data['preds'].ravel()
        assert np.array_equal(np.bincount(y), counts)
        f = 200 * np.bincount(y[y == p], minlength=len(counts)) / (counts + np.bincount(p, minlength=len(counts)))
        metrics = [100 * np.mean(y == p), np.average(f, weights=counts)]
        ref, = [r for r in rows('o2_shift/cdcp.csv') if r['dataset'] == ds and r['protocol'] == 'causal_peak']
        assert np.allclose(metrics, [float(ref[k]) for k in ['acc', 'wf1']], atol=.00006, rtol=0)
        scores['cdcp'] = [[*f, *metrics]]
        cdcp_seed = int(ref['seed'])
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
    eligible = max((k for k in list(scores)[:-1] if len(scores[k]) == 3),
                   key=lambda k: np.mean(np.array(scores[k])[:, -1]))
    a, b = [np.array(scores[k])[:, -1] for k in (list(scores)[-1], eligible)]
    paired = ds == 'm3ed'
    t = ttest_rel(a, b) if paired else ttest_ind(a, b, equal_var=False)
    entry = report[ds] = dict(
        columns=names + ['ACC', 'WF1'], scores=scores,
        run_order={k: list(legacy[ds][k]) if k in legacy.get(ds, {}) else
                   ([cdcp_seed] if len(v) == 1 else seeds) for k, v in scores.items()},
        competitor=competitor, gain=means[-1, -1] - means[best, -1],
        test=dict(comparator=eligible, method='paired' if paired else 'Welch (exploratory)',
                  alternative='two-sided', t=float(t.statistic), df=float(t.df),
                  p=float(t.pvalue), gain=float(a.mean() - b.mean())))
    print(ds, entry['test'])
    for model, mean in zip(scores, means):
        print(model, mean.round(2))

(root / 'o2_candidate/main_tables.json').write_text(json.dumps(report, indent=2) + '\n')
