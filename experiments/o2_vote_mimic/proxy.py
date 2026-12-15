"""Offline target construction. The ordinary proxy never reads rater data."""
from pathlib import Path
import sys
import torch
from torch.nn.functional import one_hot


def ent(p):
    return torch.special.entr(p).sum(-1)


def ranks(x):
    _, inv, counts = torch.unique(x, sorted=True, return_inverse=True, return_counts=True)
    mid = counts.cumsum(0).double() - 0.5 * counts
    return mid[inv] / x.numel()


def rival(q, y):
    hot = one_hot(y, q.size(1)).bool()
    off = q.masked_fill(hot, 0)
    mass = off.sum(1, keepdim=True)
    return torch.where(mass > 0, off / mass.clamp_min(1e-100), (~hot).double() / (q.size(1)-1))


def from_mass(y, dist, off):
    gt = one_hot(y, dist.size(1)).double()
    target = gt + off[:, None] * (dist - gt)
    assert target.isfinite().all() and target.min() >= 0
    torch.testing.assert_close(target.sum(1), torch.ones(len(y), dtype=torch.double))
    return target.float()


@torch.no_grad()
def proxy(p, y, mode):
    if mode not in ('entropyvote', 'constantvote'):
        raise ValueError(mode)
    assert p.ndim == 3 and p.size(1) == 3 and p.size(0) == len(y)
    assert p.isfinite().all() and p.min() >= 0
    torch.testing.assert_close(p.sum(2), torch.ones_like(p[..., 0]))
    q = p.double().mean(1)
    q /= q.sum(1, keepdim=True)
    off = ranks(ent(q))/3 if mode == 'entropyvote' else q.new_full(y.shape, 1/6)
    torch.testing.assert_close(off.mean(), q.new_tensor(1/6))
    t = from_mass(y, rival(q, y), off)
    assert torch.equal(t.argmax(1), y)
    return t


def diagnostics(p, y, ds, mode):
    """Controls requiring training votes. Explicitly separate from proxy()."""
    assert mode == 'votemass'
    b = torch.load(Path('../O2_Support_20261215')/(ds+'.bundle'), weights_only=False)
    assert torch.equal(b['y'], y) and torch.equal(b['p'], p)
    row, ok = torch.arange(len(y)), b['valid']
    v = b['h'].double()
    v /= v.sum(1, keepdim=True).clamp_min(1e-20)
    q = p.double().mean(1)
    t = from_mass(y, rival(q, y), 1-v[row, y])
    t[~ok] = p.mean(1)[~ok]
    torch.testing.assert_close(t[row, y][ok].double(), v[row, y][ok])
    return t


def summary(t, y):
    return dict(mean_entropy=float(ent(t.double()).mean()),
                target_y=float(t[torch.arange(len(t)), y].double().mean()),
                primary_argmax=int((t.argmax(1) == y).sum()))


def prepare(p, y, ds):
    for mode in sys.argv[1:]:
        human = mode == 'votemass'
        t = diagnostics(p, y, ds, mode) if human else proxy(p, y, mode)
        info = dict(method=mode, n=len(y), uses_votes=human, **summary(t, y))
        print(ds, info, flush=True)
        yield mode, t, info


def sources():
    from agreement import inputs, read
    from conditional import digest
    yield from inputs()
    if sys.argv[1:] == ['votemass']:
        return
    root = Path('../O2_KDHigh_20261213/meld')
    meta = read(root / 'T1_A1/meld.json')
    cfg = read(root / 'base/meld_O2_seed0/config.json')
    cache = root / 'T1_A1/meld.pt'
    raw = root / 'train_T3.pt'
    assert digest(raw) == meta['replay'] and digest(cache) == meta['cache']
    data = torch.load(raw, map_location='cpu', weights_only=True)
    saved = torch.load(cache, map_location='cpu', weights_only=False)
    p, y = data['p'], data['y']
    q, gt = map(torch.cat, zip(*saved.values()))
    assert list(saved) == cfg['train_dialogue_ids'] and not set(saved).intersection(cfg['test_dialogue_ids'])
    assert torch.equal(y, gt) and p.shape == (11098, 3, 7)
    torch.testing.assert_close(p.mean(1), q, atol=0, rtol=0)
    yield 'meld', p, y, cfg['classes']


if __name__ == '__main__':
    from conditional import prepare as export
    torch.set_num_threads(1)
    assert sys.argv[1:]
    export(prepare, source=sources)
