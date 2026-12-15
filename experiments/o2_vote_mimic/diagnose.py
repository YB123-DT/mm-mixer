"""Quantify how ordinary and vote-trained teachers match training annotations.

Only aggregate statistics are written. No M3ED test rater records are read.
"""
import csv
import hashlib
import json
from pathlib import Path

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch

from proxy import ent, proxy, rival, from_mass

SUPPORT = Path('../O2_Support_20261215')


def read(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def write_csv(filename, rows):
    with open(filename, 'w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def stages(b, ds):
    iem = ds == 'iemocap'
    parent = Path('../O2_KDStage_20261214' if iem else '../O2_KDStageCross_20261214')
    prefix = '' if iem else 'f4_'
    audit = json.loads((parent/f'{prefix}audit.json').read_text())
    for pct in (10, 20, 40, 60, 100):
        epoch = pct if iem else pct//2
        path = parent/f'{prefix}logits{epoch}.pt'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == audit[str(epoch)]['logits_sha256']
        d = read(path)
        labels = d if iem else read(parent/f'f4_{epoch}.pt')
        keys = b['keys']
        assert set(d) == set(labels) == set(keys)
        assert all(len(labels[k][1]) == n for k, n in zip(keys, b['lengths']))
        assert torch.equal(b['y'], torch.cat([labels[k][1] for k in keys]))
        x = torch.cat([d[k][0] if iem else d[k] for k in keys], dim=1)
        p = x.transpose(0, 1).softmax(-1)
        assert p.shape == b['p'].shape
        yield pct, mean_prob(p)


def mean_prob(p):
    assert p.isfinite().all() and p.min() >= 0
    torch.testing.assert_close(p.sum(-1), torch.ones_like(p[..., 0]))
    q = p.double().mean(1)
    return q / q.sum(1, keepdim=True)


def signal_metrics(ds, name, h, active, y, x):
    # Weight per-class AUC by eligible class size, avoiding cross-label pairs.
    denom = 0
    total = 0
    for k in y.unique():
        keep = y == k
        if active[keep].unique().numel() == 2:
            total += int(keep.sum()) * roc_auc_score(active[keep], x[keep])
            denom += int(keep.sum())
    return dict(dataset=ds, signal=name, n=len(x), n_with_alternative=int(active.sum()),
                auc=roc_auc_score(active, x), within_class_auc=total/denom,
                n_within_class=denom, rho=spearmanr(h, x)[0])


def describe(ds, b, direct, measured, targets, byclass, bins):
    assert b['keys'] == direct['keys'] and torch.equal(b['y'], direct['y'])
    valid = b['valid']
    labels, p = b['y'], b['p']
    y = labels[valid]
    row = torch.arange(len(y))
    v = b['h'][valid].double()
    v /= v.sum(1, keepdim=True)
    assert torch.all(v.isfinite()) and torch.all(v[row, y] > 0)
    h = ent(v)
    active = (v > 0).sum(1) > 1
    q = mean_prob(p)[valid]
    d = mean_prob(direct['probs'])[valid]
    assert q.shape == d.shape == v.shape
    st = {pct: ent(probs[valid]) for pct, probs in stages(b, ds)}
    signals = dict(mean_H=ent(q), mean_off_mass=1-q[row, y],
                   seed_JS=ent(q)-ent(p.double()[valid]).mean(1),
                   **{f'H_pct{pct}': value for pct, value in st.items()},
                   entropy_drop=st[10]-st[100], vote_trained_H=ent(d))
    for name, signal in signals.items():
        measured.append(signal_metrics(ds, name, h, active, y, signal))
    dist = rival(q, y)
    for name, x in dict(mean=q, entropyvote=proxy(p, labels, 'entropyvote')[valid].double(),
                        constantvote=proxy(p, labels, 'constantvote')[valid].double(),
                        votemass=from_mass(y, dist, 1-v[row, y]).double(),
                        vote_trained=d, human=v).items():
        alt = rival(x, y).argmax(1)
        match = (v[row, alt] > 0) & active
        targets.append(dict(dataset=ds, target=name, n=len(y), entropy=ent(x).mean().item(),
                            mean_y=x[row, y].mean().item(), mae_y=(x[row, y]-v[row, y]).abs().mean().item(),
                            mean_sq_l2=(v-x).square().sum(1).mean().item(),
                            n_with_alternative=int(active.sum()), top_alt_hits=int(match.sum()),
                            alt_hit_rate=int(match.sum())/int(active.sum())))
    for k, label in enumerate(b['names']):
        mask = y == k
        byclass.append(dict(dataset=ds, label=label, n=int(mask.sum()),
                            n_with_alternative=int(active[mask].sum()),
                            human_y=v[mask, k].mean().item(), teacher_y=q[mask, k].mean().item(),
                            vote_teacher_y=d[mask, k].mean().item(),
                            teacher_top_correct=int((q[mask].argmax(1) == k).sum()),
                            human_y_not_max=int((v[mask, k] < v[mask].amax(1)).sum())))
    for i, idx in enumerate(ent(q).argsort().tensor_split(5), 1):
        bins.append(dict(dataset=ds, entropy_quintile=i, n=len(idx),
                         n_with_alternative=int(active[idx].sum()),
                         rate=active[idx].double().mean().item(), teacher_H=ent(q)[idx].mean().item(),
                         human_H=h[idx].mean().item()))


if __name__ == '__main__':
    torch.set_num_threads(1)
    outputs = {k: [] for k in ('signals', 'targets', 'train_classes', 'bins')}
    for ds in ('iemocap', 'f4'):
        describe(ds, read(SUPPORT/(ds+'.bundle')), read(SUPPORT/(ds+'.direct')), *outputs.values())
    for stem, rows in outputs.items():
        write_csv(stem+'.csv', rows)
