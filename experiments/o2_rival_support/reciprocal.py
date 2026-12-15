"""Cross-dialogue rival distributions and reciprocal soft-label targets."""
from pathlib import Path
import sys
import torch
from torch.nn.functional import one_hot

MODES = ('return', 'local', 'directed', 'flat', 'cehalf', 'centroid', 'peer', 'crowd')


def graph(rows, y, lengths):
    """Per dialogue, mean row for each annotated class outside that dialogue."""
    groups = torch.arange(len(lengths)).repeat_interleave(torch.as_tensor(lengths))
    assert len(groups) == len(y)
    c = rows.shape[1]
    idx = c * groups + y
    sums = torch.zeros(len(lengths)*c, c, dtype=torch.float64)
    sums.index_add_(0, idx, rows.double())
    sums = sums.view(-1, c, c)
    counts = idx.bincount(minlength=len(lengths)*c).view(-1, c, 1)
    rem = counts.sum(0) - counts
    assert (rem > 0).all(), 'each label requires at least two dialogues'
    B = ((sums.sum(0) - sums) / rem).float()
    assert B.min() >= -1e-7
    torch.testing.assert_close(B.sum(-1), torch.ones_like(B[..., 0]))
    return B.clamp_min(0)[groups]


def recipe(b, mode):
    q, y = b['p'].mean(1), b['y']
    n, c = q.shape
    gt = one_hot(y, c).float()
    r = q * (1 - gt)
    cond = r / r.sum(1, keepdim=True).clamp_min(1e-30)
    idx = torch.arange(n)
    B = graph(cond, y, b['lengths'])
    outward = B[idx, y]
    inward = B.transpose(1, 2)[idx, y]
    if mode in ('return', 'local', 'directed', 'flat'):
        # Sample a rival and ask if a different instance of that class would nominate y.
        # A reciprocal pair splits a vote, a non-reciprocal one casts a full vote for y.
        cross = (cond if mode == 'local' else outward) * inward
        mass = .5 * cross.sum(1, keepdim=True)
        if mode == 'directed':
            extras = mass * outward
        elif mode == 'flat':
            extras = mass * (1 - gt)/(c - 1)
        else:
            extras = .5 * cross
        ref = (1 - mass) * gt + extras
    elif mode == 'cehalf':
        ref = gt
    elif mode == 'centroid':
        ref = graph(q, y, b['lengths'])[idx, y]
    elif mode == 'peer':
        # Draw one rival from another dialogue. Same mass as original mean conditional on y.
        ref = graph(q, y, b['lengths'])[idx, y]
        size = (ref * (1 - gt)).sum(1, keepdim=True)
        ref = (1 - size) * gt + size * outward
    elif mode == 'crowd':
        # Extra-annotation comparison. Ignore ambiguous mappings even in the reference.
        counts = b['h']
        valid = b['valid'] & (counts.sum(1) > 0)
        v = counts / counts.sum(1, keepdim=True).clamp_min(1e-12)
        lengths = [int(x.sum()) for x in valid.split(b['lengths'])]
        Bv = graph(v[valid], y[valid], lengths)
        ref = q.clone()
        ref[valid] = Bv[torch.arange(int(valid.sum())), y[valid]]
    else:
        raise ValueError(mode)
    assert ref.min() >= 0 and torch.isfinite(ref).all()
    torch.testing.assert_close(ref.sum(1), torch.ones(n))
    t = .5*(q + ref)
    torch.testing.assert_close(t.sum(1), torch.ones(n))
    return t, dict(method=mode, n=n, tv=float(.5*(t-q).abs().sum(1).mean()),
                   top_changed=int((q.argmax(1)!=t.argmax(1)).sum()),
                   rival_changed=int((r.argmax(1)!=(t*(1-gt)).argmax(1)).sum()),
                   mean_py=float((t*gt).sum(1).mean()), errors=int((t.argmax(1)!=y).sum()))


if __name__ == '__main__':
    from cv import run
    run(Path(sys.argv[1]), sys.argv[3:] or MODES, tuple(map(int, sys.argv[2].split(','))), recipe)
