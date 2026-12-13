"""Audit CDCP replays against O2. Pass the local CDCP directory as argument."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from evaluate import ROOT, OUT, cases, metrics


def compare(cdcp, dataset, seed):
    cfg = json.loads((ROOT / 'dialogue_css_block_order_20261211/runs' /
                      f'{dataset}_O2_seed0/config.json').read_text())
    audit = json.loads((cdcp / 'reproduction/feature_audit.json').read_text())
    assert audit['datasets'][dataset.upper()]['sha256'] == cfg['pickle_sha256']
    rows = {(r['dialogue_id'], int(r['utterance_index'])): r
            for r in cases if r['group'] == 'all_test' and r['dataset'] == dataset}
    order = {str(d): i for i, d in enumerate(cfg['test_dialogue_ids'])}
    keys = sorted(rows, key=lambda k: (order[k[0]], k[1]))
    labels = [int(rows[k]['label']) for k in keys]
    causal = cdcp / 'runs/causal_20261211' / dataset.upper()
    final = cdcp / 'runs/fixed_final_20261211' / dataset.upper()
    files = [
        ('causal_peak', causal / 'official_best_evaluation.npz', seed),
        ('causal_final', causal / 'evaluation.npz', seed),
        ('bidirectional_final', final / 'evaluation.npz', seed),
    ]
    if dataset == 'meld':
        files.append(('released_bidirectional', cdcp / 'reproduction/official_meld_evaluation.npz', 'unknown'))
    for protocol, path, run_seed in files:
        with np.load(path) as data:
            assert data['labels'].tolist() == labels
            preds = data['preds'].tolist()
        if protocol == 'causal_peak':
            previous = [int(rows[k]['previous_same_true'] or -1) for k in keys]
            indices = {i for i, c in enumerate(previous) if c >= 0 and c != labels[i]}
            common = {i for i in indices if preds[i] != labels[i]}
            retained = {i for i in common if preds[i] == previous[i]}
            for s in (0, 1, 42):
                run = ROOT / 'dialogue_css_block_order_20261211/runs' / f'{dataset}_O2_seed{s}'
                config = json.loads((run / 'config.json').read_text())
                assert config['test_dialogue_ids'] == cfg['test_dialogue_ids']
                o2 = json.loads((run / 'best_test_predictions.json').read_text())
                assert o2['labels'] == labels
                common = {i for i in common if o2['predictions'][i] != labels[i]}
                retained = {i for i in retained if o2['predictions'][i] == previous[i]}
            print(dataset, 'all four wrong', len(common), 'all four predict previous', len(retained))
        row = metrics(dataset, run_seed, rows, keys, labels, preds, cfg['classes'])
        yield dict(protocol=protocol, **row, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    root = Path(sys.argv[1])
    results = [*compare(root, 'iemocap', 51061), *compare(root, 'meld', 65256)]
    with (OUT / 'cdcp.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator='\n')
        writer.writeheader()
        for row in results:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k,v in row.items()})
