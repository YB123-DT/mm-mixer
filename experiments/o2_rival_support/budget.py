"""Three-teacher controls. Every teacher seed is represented exactly once per trio."""
from pathlib import Path
import sys

import torch
from torch.nn.functional import one_hot

SEEDS = (0, 1, 42)
TRIOS = tuple(f'{tag}{s}' for tag in ('onece', 'onevote') for s in SEEDS)
MODES = ('direct', 'halfvote', 'allvotes', 'six') + TRIOS


def direct(b):
    """Use votes if mapped, otherwise the CSS class. No teacher predictions."""
    h = b['h']
    valid = b['valid'] & (h.sum(1) > 0)
    gt = one_hot(b['y'], h.shape[1]).to(h)
    votes = h / h.sum(1, keepdim=True).clamp_min(1e-12)
    return torch.where(valid[:, None], votes, gt)


def sources(mode):
    if mode == 'six':
        return SEEDS, SEEDS
    if mode == 'allvotes':
        return (), SEEDS
    if mode in ('direct', 'halfvote'):
        return (), ()
    if mode not in TRIOS:
        raise ValueError(mode)
    solo = next(s for s in SEEDS if mode in (f'onece{s}', f'onevote{s}'))
    other = tuple(s for s in SEEDS if s != solo)
    return ((solo,), other) if mode.startswith('onece') else (other, (solo,))


def pool(ce, votes, mode):
    a, b = sources(mode)
    assert b
    v = votes[:, [SEEDS.index(s) for s in b]].mean(1)
    if not a:
        return v
    q = ce[:, [SEEDS.index(s) for s in a]].mean(1)
    return .5 * (q + v)


def recipe(b, mode, root=Path('.')):
    a, v = sources(mode)
    y = b['y']
    if not v:
        t = direct(b)
        if mode == 'halfvote':
            t = .5 * (t + one_hot(y, t.shape[1]))
        hashes = {}
    else:
        from panel import panel_bank
        bank = panel_bank(b, root, suffix='.direct')
        assert tuple(bank['hashes']) == SEEDS
        hashes = {s: bank['hashes'][s] for s in v}
        t = pool(b['p'], bank['probs'], mode)
    assert t.shape == b['h'].shape and t.min() >= 0 and torch.isfinite(t).all()
    torch.testing.assert_close(t.sum(1), torch.ones(len(y)), rtol=0, atol=1e-6)
    return t, dict(method=mode, n=len(y), ce_seeds=list(a), vote_seeds=list(v),
                   vote_models=hashes, mean_py=float(t[torch.arange(len(y)), y].mean()),
                   errors=int((t.argmax(1) != y).sum()), fallback='CSS class in vote supervision')


if __name__ == '__main__':
    from cv import run
    run(Path(sys.argv[1]), sys.argv[3:] or MODES, tuple(map(int, sys.argv[2].split(','))), recipe)
