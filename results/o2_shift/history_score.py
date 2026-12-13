"""Compare archived O2 vs self-only attention and separately retrained M-D models."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean

from evaluate import OUT, ROOT, cases, metrics


def read(path):
    return json.loads(path.read_text())


def summarize(root, ds, seed):
    key = f'{ds}_O2_seed{seed}'
    original = ROOT / 'dialogue_css_block_order_20261211/runs' / key
    trained = root / 'runs' / key
    cfg = read(original / 'config.json')
    order = {str(d): i for i, d in enumerate(cfg['test_dialogue_ids'])}
    rows = {(r['dialogue_id'], int(r['utterance_index'])): r for r in cases if r['dataset'] == ds}
    keys = sorted(rows, key=lambda k: (order[k[0]], k[1]))
    labels = [int(rows[k]['label']) for k in keys]
    prior = [int(rows[k]['previous_same_true'] or -1) for k in keys]
    base = read(original / 'best_test_predictions.json')
    epoch = read(original / 'best_test_metrics.json')['epoch']
    assert read(trained / 'status.json')['epochs'] == cfg['training']['epochs']
    epochs = read(trained / 'history.json')
    assert len(epochs) == cfg['training']['epochs']
    peak = max(epochs, key=lambda row: row['weighted_f1'])
    runs = [('O2', base, epoch), ('self_only', read(root / 'masked' / (key + '.json')), epoch),
            ('no_L', read(trained / 'best_test_predictions.json'), peak['epoch'])]
    for mode, data, selected in runs:
        assert labels == data['labels']
        p = data['predictions']
        row = metrics(ds, seed, rows, keys, labels, p, cfg['classes'])
        assert abs(row['wf1'] - 100*data['weighted_f1']) < 1e-8
        if mode == 'no_L':
            assert abs(row['wf1'] - 100*peak['weighted_f1']) < 1e-8
        # Direction: from each comparator to full O2.
        for group in ('all', 'shift', 'stay'):
            indices = [i for i, (a, b) in enumerate(zip(labels, prior))
                       if group == 'all' or (b >= 0 and (a != b) == (group == 'shift'))]
            for name, hit in [('rescued', True), ('harmed', False)]:
                changed = [i for i in indices if (base['predictions'][i] == labels[i]) == hit
                           and (p[i] == labels[i]) != hit]
                row[group + '_' + name] = len(changed)
                if group == 'shift':
                    wrong = p if hit else base['predictions']
                    row['old_' + name] = sum(wrong[i] == prior[i] for i in changed)
        yield dict(mode=mode, epoch=selected, **row)


if __name__ == '__main__':
    with (OUT / 'history.csv').open('w', newline='') as f:
        writer = None
        for dataset in ('iemocap', 'meld'):
            runs = [list(summarize(Path(sys.argv[1]), dataset, seed)) for seed in (0, 1, 42)]
            for group in zip(*runs):
                avg = {k: mean(r[k] for r in group) for k in group[0] if k not in ('dataset','seed','epoch','mode')}
                avg.update(dataset=dataset, mode=group[0]['mode'], seed='mean', epoch='')
                if writer is None:
                    writer = csv.DictWriter(f, group[0], lineterminator='\n')
                    writer.writeheader()
                for row in (*group, avg):
                    writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k,v in row.items()})
