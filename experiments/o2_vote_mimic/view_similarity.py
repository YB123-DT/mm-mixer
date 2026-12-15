"""Retrospective comparison to training annotations. Never used to select a target."""
import json
from pathlib import Path

import torch

from diagnose import SUPPORT, ent, read, rival, signal_metrics, write_csv

VIEW = Path('../O2_ViewTransfer_20261215')
COUNT = Path('../O2_ViewCount_20261215')
CSS = Path('../O2_CSSViews_20261215')
REUSE = Path('../O2_ViewReuse_20261215')
CROSS = Path('../O2_ViewReuseCross_20261215')


def bank(path, b, css=False):
    items = read(path)
    assert list(items) == b['keys']
    if css:
        q, labels = zip(*items.values())
        assert [len(y) for y in labels] == b['lengths']
        assert torch.equal(torch.cat(labels), b['y'])
        return torch.cat(q)
    assert [p.shape[1] for p in items.values()] == b['lengths']
    return torch.cat(list(items.values()), dim=1).transpose(0, 1)


def load_views(ds, b):
    base = b['p'].mean(1)
    if ds == 'f4':
        assert torch.equal(bank(VIEW/'f4.pt', b), b['p'])
        split = dict(mix=VIEW/'f4_mix.pt', tv=COUNT/'tvonly.pt',
                     six=COUNT/'six.pt', reuse=REUSE/'reuse.pt')
        views = {name: bank(file, b).squeeze(1) for name, file in split.items()}
    else:
        assert ds == 'iemocap'
        ref = Path('../O2_KDHigh_20261213/iemocap/T1_A1/iemocap.pt')
        assert torch.equal(bank(ref, b, True), base)
        views = dict(tv=bank(CSS/'iemocap_tv.pt', b, True))
        for name, directory in [('mix', CSS), ('laonly', CSS), ('reuse', CROSS)]:
            dest = directory/f'iemocap_{name}'
            info = json.loads((dest/'iemocap.json').read_text())
            assert info['method'] == name
            views[name] = bank(dest/'iemocap.pt', b, True)
        other = bank(CROSS/'iemocap_reuse.pt', b, True)
        torch.testing.assert_close(views['reuse'], (base+other)/2, atol=0, rtol=0)
    torch.testing.assert_close(views['mix'], (base+views['tv'])/2, atol=0, rtol=0)
    return dict(mean=base, **views)


def measured(ds, b):
    valid = b['valid']
    v = b['h'][valid].double()
    v /= v.sum(1, keepdim=True)
    y = b['y'][valid]
    active = (v > 0).sum(1) > 1
    row = torch.arange(len(y))
    for name, full in load_views(ds, b).items():
        assert full.shape == b['h'].shape and full.isfinite().all() and full.min() >= 0
        x = full[valid].double()
        torch.testing.assert_close(x.sum(1), torch.ones(len(y), dtype=x.dtype), atol=1e-6, rtol=0)
        x /= x.sum(1, keepdim=True)
        other = rival(x, y)
        hit = (v[row, other.argmax(1)] > 0) & active
        if name == 'mean':
            old = hit
        correct = hit & ~old
        lost = old & ~hit
        assert int((hit.long()-old.long()).sum()) == int(correct.sum()-lost.sum())
        signal = signal_metrics(ds, name, ent(v), active, y, ent(x))
        yield dict(dataset=ds, method=name, examples=len(y), alternatives=int(active.sum()),
                   alt_hits=int(hit.sum()), alt_hit_rate=float(hit.sum()/active.sum().double()),
                   new_hits=int(correct.sum()), lost_hits=int(lost.sum()),
                   mean_y=float(x[row,y].mean()), entropy=float(ent(x).mean()),
                   mean_sq_l2=float((v-x).square().sum(1).mean()),
                   mean_sq_l2_alternatives=float((rival(v,y)-other)[active].square().sum(1).mean()),
                   auc=signal['auc'], within_class_auc=signal['within_class_auc'])


if __name__ == '__main__':
    torch.set_num_threads(1)
    write_csv('view_similarity.csv', [r for ds in ('iemocap', 'f4')
                                     for r in measured(ds, read(SUPPORT/(ds+'.bundle')))])
