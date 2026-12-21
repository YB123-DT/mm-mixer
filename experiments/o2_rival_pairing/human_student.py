"""Run from repository root with private cached predictions. No training."""
from pathlib import Path
import numpy as np

# Same private annotation reader as audit.py, without running score.py's report.
exec(Path('experiments/o2_view_quality/score.py').read_text().split('def score(ds)')[0])
root = Path('../mm_probe_1218')
for ds in ('iemocap', 'f4'):
    data = np.load(root / f'{ds}.npz')
    y, lengths, p = (data[k] for k in ('y', 'lengths', 'p'))
    single = np.load(root / f'{ds}_single.npy')
    doc = np.repeat(np.arange(len(lengths)), lengths)
    valid = np.arange(len(y)) != np.repeat(np.r_[0, lengths.cumsum()[:-1]], lengths)
    assert len(p) == 6 and p.shape == single.shape
    np.testing.assert_allclose(p[:, ~valid], single[:, ~valid], atol=3e-5)
    if ds == 'iemocap':
        ref = np.load(private / 'iemocap.npz')
        np.testing.assert_array_equal(ref['y'], y)
        np.testing.assert_allclose(ref['tav'], p[2], atol=2e-6)
        votes = iem(ref['ids'], y)
    else:
        votes = np.load(root / 'private_votes.npy')
    mask = np.eye(p.shape[-1])[y]
    human = (votes > 0) & (mask == 0)
    use = valid & human.any(1)
    assert use.sum() == (1121 if ds == 'iemocap' else 2197)
    if ds == 'f4':
        key = 100*y + (single[:3].mean(0)-mask).argmax(1)
        cells = [len(set(doc[use & (key == k)])) for k in np.unique(key[use])]
        assert sum(use & np.isin(key, np.unique(key[use])[np.array(cells)>1])) == 2196
    x = np.stack([p, single])
    np.testing.assert_allclose(x.sum(-1), 1, atol=1e-5)
    rivals = np.where(mask, -np.inf, x).argmax(-1)
    hits = human[np.arange(len(y)), rivals].reshape(2, 2, 3, -1)
    w = np.random.default_rng(42).multinomial(len(lengths), np.ones(len(lengths))/len(lengths), 3000)
    print(ds, 'WF1 check')
    for pred in p.argmax(-1):
        c = np.bincount(10*y.astype(int)+pred, minlength=100).reshape(10,10)
        n = c.sum(1)
        print(round(100*(2*n*c.diagonal()/np.maximum(1,n+c.sum(0))).sum()/len(y), 3))
    for group, keep in [('all', use), ('all six correct with history', use & (p.argmax(-1)==y).all(0))]:
        print(ds, group, keep.sum(), 'turns', len(np.unique(doc[keep])), 'dialogues')
        rates = 100*hits[...,keep].mean(-1)
        for name, r in zip(['history CE','history KD','reply CE','reply KD'], rates.reshape(4,3)):
            print(name, r.round(3), 'mean', round(r.mean(),3))
        diff = hits[:,1].astype(float)-hits[:,0]
        for name, delta in zip(['history','reply','interaction'], [*diff,diff[0]-diff[1]]):
            n = np.bincount(doc, weights=keep)
            gain = np.bincount(doc, weights=delta.mean(0)*keep)
            boot = 100*(w@gain)/(w@n)
            print(name, 'KD-CE pp', (100*delta[:,keep].mean(1)).round(3),
                  'mean', round(100*gain.sum()/n.sum(),3), 'CI', np.percentile(boot,[2.5,97.5]).round(3))
