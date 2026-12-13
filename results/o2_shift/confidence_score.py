"""Fixed, label-free switches. Only scoring uses ground truth."""
import csv
import sys
from pathlib import Path
from statistics import mean

import numpy as np

from history_score import OUT, ROOT, cases, metrics, read


def score(root, ds, seed):
    key = f'{ds}_O2_seed{seed}'
    base = ROOT / 'dialogue_css_block_order_20261211/runs' / key
    cfg = read(base / 'config.json')
    rows = {(r['dialogue_id'], int(r['utterance_index'])): r for r in cases if r['dataset'] == ds}
    order = {str(d): i for i, d in enumerate(cfg['test_dialogue_ids'])}
    keys = sorted(rows, key=lambda k: (order[k[0]], k[1]))
    index = {k: i for i, k in enumerate(keys)}
    prior = np.array([index[d, int(rows[d,t]['previous_same'])] if rows[d,t]['previous_same'] else -1
                      for d,t in keys])
    assert (prior < np.arange(len(keys))).all()
    with np.load(root/'confidence'/f'{key}.npz') as archive:
        full, single = archive['full'], archive['self']
    a, b = full.argmax(1), single.argmax(1)
    assert a.tolist() == read(base/'best_test_predictions.json')['predictions']
    assert b.tolist() == read(root/'masked'/f'{key}.json')['predictions']
    eligible = (prior >= 0) & (a != b)
    repeats = a == a[prior.clip(min=0)]
    stronger = single.max(1) > full.max(1)
    switches = {'O2': np.zeros_like(eligible), 'all_disagreements': eligible,
                'repeat': eligible & repeats, 'confidence': eligible & stronger,
                'both': eligible & repeats & stronger}
    y = np.array([int(rows[k]['label']) for k in keys])
    shift = (prior >= 0) & (y != y[prior.clip(min=0)])
    for name, subset in [('disagree', eligible), ('repeat', eligible & repeats)]:
        # Conditional AUROC among cases where exactly one prediction is correct.
        delta = single.max(1) - full.max(1)
        pos, neg = delta[subset & (b == y)], delta[subset & (a == y)]
        pairs = pos[:, None] - neg[None, :]
        auc = (np.sum(pairs > 0) + 0.5*np.sum(pairs == 0)) / pairs.size
        print(ds, seed, name, len(pos), len(neg), round(float(auc), 5), sep=',')
    for policy, switch in switches.items():
        p = np.where(switch, b, a)
        scores = metrics(ds, seed, rows, keys, y.tolist(), p.tolist(), cfg['classes'])
        gain = switch & (b == y)
        loss = switch & (a == y)
        assert gain.sum()-loss.sum() == (p==y).sum()-(a==y).sum()
        yield dict(dataset=ds, seed=seed, policy=policy, count=int(switch.sum()),
                   fixed=int(gain.sum()), broken=int(loss.sum()), net=int(gain.sum()-loss.sum()),
                   shift_net=int(gain[shift].sum()-loss[shift].sum()),
                   stay_net=int(gain[~shift].sum()-loss[~shift].sum()),
                   **{k:scores[k] for k in ('wf1','acc','shift_acc','stay_acc','her')})


if __name__ == '__main__':
    with (OUT/'confidence.csv').open('w', newline='') as f:
        writer = None
        for ds in ('iemocap','meld'):
            for group in zip(*(score(Path(sys.argv[1]), ds, s) for s in (0,1,42))):
                avg = {k:mean(r[k] for r in group) for k in group[0] if k not in ('dataset','seed','policy')}
                avg.update(dataset=ds, seed='mean', policy=group[0]['policy'])
                if writer is None:
                    writer = csv.DictWriter(f, group[0], lineterminator='\n')
                    writer.writeheader()
                for row in (*group, avg):
                    writer.writerow({k:round(v,4) if isinstance(v,float) else v for k,v in row.items()})
