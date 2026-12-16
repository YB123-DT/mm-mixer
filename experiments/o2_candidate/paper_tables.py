"""Regenerate main-table metrics from the archived O2 runs and causal replays.

Read aggregate files only. The model order is fixed before ranking.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel, ttest_ind

root = Path('results')
legacy = json.loads((root / 'o2_candidate/legacy_matrices.json').read_text())
m3 = json.loads((root / 'o2_m3ed/summary.json').read_text())
english = json.loads((root/'o2_candidate/restored_rows.json').read_text())
cdcp = json.loads((root/'o2_candidate/cdcp_triples.json').read_text())
for file in ['graphs/summary.json','extra/extra_summary.json','reference.json']:
    for model, block in json.loads((root/'o2_m3ed'/file).read_text()).items():
        m3[model.lower().replace('-', '')] = block
all_models = ['dialoguernn','mmgcn','mmdfn','m3net','ada2i','sdt','magtkd','confilmer','css','cdcp']
seeds = [0, 1, 42]
report = {}


def rows(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


for ds in ['iemocap', 'meld', 'm3ed']:
    scores, ids = {}, {}
    # M3ED lacks MAGTKD's supervised first stage. Keep its fusion-only run in reference.json.
    order = [m for m in all_models if ds != 'm3ed' or m != 'magtkd']
    if ds == 'm3ed':
        names = 'Happy Neutral Sad Disgust Anger Fear Surprise'.split()
        for model in order + ['f4/kd']:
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
        for model, runs in {**english[ds], 'cdcp':cdcp[ds]}.items():
            scores[model] = [r['class_f1'] + [r['acc'],r['wf1']] for r in runs]
            ids[model] = [r['seed'] for r in runs]
        for model in legacy[ds]:
            ids[model] = list(legacy[ds][model])
        scores['kd'] = []
        for seed in seeds:
            ref, = [r for r in rows('o2_candidate/peaks.csv') if r['dataset'] == ds
                    and r['mode'] == 'K1' and int(r['seed']) == seed]
            by_class = {r['label']: float(r['f1']) for r in rows(f'o2_kd_extended/{ds}/classes.csv')
                        if float(r['T']) == float(r['alpha']) == 1 and int(r['seed']) == seed}
            f = [by_class[k] for k in names]
            assert abs(np.average(f, weights=counts) - float(ref['wf1'])) < 1e-7
            scores['kd'].append(f + [float(ref['acc']), float(ref['wf1'])])
    scores = {k:scores[k] for k in order + ['f4/kd' if ds=='m3ed' else 'kd']}
    assert all(len(runs)==3 for runs in scores.values())
    means = np.stack([np.mean(v, axis=0) for v in scores.values()])
    best = np.argmax(means[:-1, -1])
    competitor = list(scores)[best]
    eligible = competitor
    a, b = [np.array(scores[k])[:, -1] for k in (list(scores)[-1], eligible)]
    paired = ds == 'm3ed' or eligible == 'cdcp'
    t = ttest_rel(a, b) if paired else ttest_ind(a, b, equal_var=False)
    entry = report[ds] = dict(
        columns=names + ['ACC', 'WF1'], scores=scores,
        run_order={k:ids.get(k,seeds) for k in scores},
        competitor=competitor, gain=means[-1, -1] - means[best, -1],
        test=dict(comparator=eligible, method='paired' if paired else 'Welch (exploratory)',
                  alternative='two-sided', t=float(t.statistic), df=float(t.df),
                  p=float(t.pvalue), gain=float(a.mean() - b.mean())))
    print(ds, entry['test'])
    for model, mean in zip(scores, means):
        print(model, mean.round(2))

(root / 'o2_candidate/main_tables.json').write_text(json.dumps(report, indent=2) + '\n')
