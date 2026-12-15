"""Match rival preferences to annotation counts in the four internal development sessions."""
from pathlib import Path
import csv
import torch
from torch.nn.functional import one_hot
from folds import SEEDS, config, read, reference

CACHE = Path('../MM_Mixer_O2Similarity_20261212/cache')


def heldout(b):
    spans = dict(zip(b['keys'], torch.arange(len(b['y'])).split(b['lengths'])))
    p = torch.full_like(b['p'], float('nan'))
    session = torch.zeros_like(b['y'])
    for f in range(1, 5):
        ids = config(f, 0)['dev_dialogue_ids']
        index = torch.cat([spans[key] for key in ids])
        assert not session[index].any()
        for j, seed in enumerate(SEEDS):
            assert config(f, seed)['dev_dialogue_ids'] == ids
            path = reference(f, seed)
            original = read(path/'best_dev_predictions.json')
            y, _, z = torch.load(CACHE/path.name, weights_only=True, map_location='cpu')
            assert torch.equal(b['y'][index], y)
            assert y.tolist() == original['labels']
            assert z.argmax(1).tolist() == original['predictions']
            p[index, j] = z.softmax(1)
        session[index] = f
    assert session.min() == 1 and torch.isfinite(p).all()
    return p, session


def compare(b, p, session):
    y, h, valid = b['y'], b['h'], b['valid']
    q = p.mean(1)
    n, c = q.shape
    ii = torch.arange(n)
    gt = one_hot(y, c).bool()
    j = q.masked_fill(gt, -1).argmax(1)
    alt = p.masked_fill(gt[:, None], -1).argmax(2)
    unanimous = (alt == j[:, None]).all(1)
    wrong = q.argmax(1) != y
    endorsed = (h[ii, j] > 0).double()
    folds = [session == f for f in range(1, 5)]
    strata = (y + session * c) * 21 + (q[ii, y] * 20).long()
    dialogues = torch.arange(len(b['keys'])).repeat_interleave(torch.tensor(b['lengths']))
    rng = torch.Generator().manual_seed(20261215)
    # Re-sample dialogues separately within each fixed training session.
    draws = []
    for mask in folds:
        d = dialogues[mask].unique()
        draws.append(d[torch.randint(len(d), (2000, len(d)), generator=rng)])
    draw = torch.cat(draws, 1)
    groups = dict(all=valid, correct=~wrong, wrong=wrong, consensus=unanimous, split=~unanimous,
                  wrong_consensus=wrong & unanimous, wrong_split=wrong & ~unanimous)
    for group, sub in groups.items():
        keep = valid & sub
        expected = torch.zeros_like(endorsed)
        for key in strata[keep].unique():
            idx = (strata == key) & keep
            mean = (h[idx] > 0).double().mean(0)
            expected[idx] = mean[j[idx]]
        gap = (endorsed - expected) * keep
        count = torch.bincount(dialogues, weights=keep.double())
        diff = torch.bincount(dialogues, weights=gap)
        rep = diff[draw].sum(1) / count[draw].sum(1).clamp_min(1)
        ci = 100 * torch.quantile(rep, torch.tensor([.025, .975], dtype=rep.dtype))
        yield [group, int(keep.sum()), int(endorsed[keep].sum()),
               *[round(100*float(x[keep].mean()), 3) for x in (endorsed, expected, gap)],
               *[round(float(x), 3) for x in ci],
               *[round(100*float(gap[m & keep].mean()), 3) for m in folds]]


if __name__ == '__main__':
    bundle = torch.load('iemocap.bundle', map_location='cpu', weights_only=False)
    probs, session = heldout(bundle)
    with open('heldout.csv', 'w') as out:
        w = csv.writer(out, lineterminator='\n')
        w.writerow('subset n endorsed pct matched_expectation gap_pp low high ses1 ses2 ses3 ses4'.split())
        w.writerows(compare(bundle, probs, session))
