"""Compare CSS and SDT against the archived O2 and causal CDCP decisions."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from evaluate import OUT, ROOT, cases, metrics


def compare(dataset, runs, cdcp):
    base = ROOT / 'dialogue_css_block_order_20261211/runs'
    cfg = json.loads((base / f'{dataset}_O2_seed0/config.json').read_text())
    rows = {(r['dialogue_id'], int(r['utterance_index'])): r for r in cases if r['dataset'] == dataset}
    order = {str(d): i for i, d in enumerate(cfg['test_dialogue_ids'])}
    keys = sorted(rows, key=lambda k: (order[k[0]], k[1]))
    y = [int(rows[k]['label']) for k in keys]
    predictions = []
    scores = []
    for run in runs:
        if run['dataset'] != dataset:
            continue
        assert run['pickle_sha'] == cfg['pickle_sha256'] and run['labels'] == y
        p = run['predictions']
        row = metrics(dataset, run['seed'], rows, keys, y, p, cfg['classes'])
        for k in ('acc', 'wf1'):
            assert abs(row[k]/100 - run[k]) < 1e-8, (dataset, run['model'], k, row[k], run[k])
        scores.append(dict(model=run['model'], epoch=run['epoch'], **row, **{
            k: run[k] for k in ('source_sha', 'checkpoint_sha', 'pickle_sha', 'torch_version')}))
        predictions.append(p)
    assert sorted(row['model'] for row in scores) == ['css', 'sdt']
    for seed in (0, 1, 42):
        pred = json.loads((base / f'{dataset}_O2_seed{seed}/best_test_predictions.json').read_text())
        assert pred['labels'] == y
        predictions.append(pred['predictions'])
    with np.load(cdcp / dataset.upper() / 'official_best_evaluation.npz') as data:
        assert data['labels'].tolist() == y
        predictions.append(data['preds'].tolist())
    prior = np.array([int(rows[k]['previous_same_true'] or -1) for k in keys])
    shift = (prior >= 0) & (prior != y)
    all_wrong = shift & (np.array(predictions) != y).all(axis=0)
    all_prior = shift & (np.array(predictions) == prior).all(axis=0)
    return scores, dict(dataset=dataset, shift=shift.sum(), all_wrong=all_wrong.sum(),
                        all_prior=all_prior.sum(), prior_neutral=(all_prior & (prior == cfg['classes'].index('neutral'))).sum())


if __name__ == '__main__':
    runs = json.loads(Path(sys.argv[1]).read_text())
    scores, overlap = [], []
    for ds in ('iemocap', 'meld'):
        result, shared = compare(ds, runs, Path(sys.argv[2]) / 'runs/causal_20261211')
        scores.extend(result)
        overlap.append(shared)
    for name, table in [('css_sdt', scores), ('overlap', overlap)]:
        with (OUT / f'{name}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, table[0], lineterminator='\n')
            writer.writeheader()
            for row in table:
                writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
