"""Keep teacher confidence and change only which rival emotions a student sees."""
from pathlib import Path
import sys

import torch
from torch.nn.functional import one_hot
from targets import shuffled

MODES = ('unaligned', 'classonly', 'equal', 'randomize', 'panel', 'panelfull', 'panelmix', 'panelid', 'panelcross')
PANEL = tuple(m for m in MODES if m.startswith('panel'))


def transfer(q, y, source):
    """Pool off-label evidence, then restore q[y] exactly. Equivalent to a KL projection."""
    gt = one_hot(y, q.shape[1]).bool()
    rest = q.masked_fill(gt, 0)
    mass = rest.sum(1, keepdim=True)
    joint = rest + source.masked_fill(gt, 0)
    t = torch.where(gt, q, joint * (mass / joint.sum(1, keepdim=True).clamp_min(1e-30)))
    assert torch.equal(t[gt], q[gt])
    return t


def held_class(h, y, lengths, use):
    from reciprocal import graph
    heights = [int(g.sum()) for g in use.split(lengths)]
    rows = graph(h[use], y[use], heights)
    out = h.clone()
    out[use] = rows[torch.arange(len(rows)), y[use]]
    return out


def panel_bank(b, root, suffix='.panel'):
    keys = b['keys']
    if len(keys) == 685:
        stem = 'f4'
    elif len(keys) == 120:
        stem = 'iemocap'
    else:
        f, = {1,2,3,4} - {int(k[4]) for k in keys}
        stem = 'cv'+str(f)
    obj = torch.load(root/(stem+suffix), weights_only=True)
    assert obj['keys'] == keys and torch.equal(obj['y'], b['y'])
    assert obj['probs'].shape == b['p'].shape and torch.isfinite(obj['probs']).all()
    return obj


def panel_reference(b, root):
    obj = panel_bank(b, root)
    return obj['probs'].mean(1), obj['hashes']


def recipe(b, mode, root=Path('.')):
    q, y, h = b['p'].mean(1), b['y'], b['h']
    use = b['valid'] & (h.sum(1)>0)
    a = h / h.sum(1, keepdim=True).clamp_min(1e-20)
    gt = one_hot(y, q.shape[1]).bool()
    hashes = {}
    if mode in PANEL:
        panel, hashes = panel_reference(b, root)
        if mode == 'panel':
            t = panel
        elif mode == 'panelfull':
            t = .5*(panel + a)
        elif mode == 'panelmix':
            t = .5*(q + panel)
        elif mode == 'panelid':
            t = transfer(panel, y, a)
        elif mode == 'panelcross':
            t = transfer(q, y, panel)
    elif mode == 'unaligned':
        t = transfer(q, y, shuffled(a, q, y, use))
    elif mode == 'classonly':
        t = transfer(q, y, held_class(a, y, b['lengths'], use))
    elif mode == 'equal':
        # Put equal weight on the two *conditional* rival distributions when both exist.
        mass = q.masked_fill(gt, 0).sum(1, keepdim=True)
        other = a.masked_fill(gt, 0)
        src = mass * other / other.sum(1, keepdim=True).clamp_min(1e-20)
        t = transfer(q, y, src)
    elif mode == 'randomize':
        # Keep the example's vote mass but randomly rename its alternative emotions.
        # Preserve all non-target vote values and their entropy.
        g = torch.Generator().manual_seed(20261215)
        order = torch.rand((len(y), q.shape[1]-1), generator=g).argsort(1)
        v = a.clone()
        v[~gt] = a[~gt].view(len(y),-1).gather(1,order).flatten()
        t = transfer(q, y, v)
    else:
        raise ValueError(mode)
    t = torch.where(use[:,None], t, q)
    assert torch.isfinite(t).all() and t.min()>=0
    torch.testing.assert_close(t.sum(1), torch.ones(len(t)))
    if mode not in PANEL or mode == 'panelcross':
        assert torch.equal(t[gt], q[gt])
    elif mode == 'panelid':
        mask = gt & use[:,None]
        assert torch.equal(t[mask], panel[mask])
    diff = t.masked_fill(gt,-1).argmax(1)!=q.masked_fill(gt,-1).argmax(1)
    return t, dict(method=mode, n=len(y), extra_teachers=hashes,
                   tv=float(.5*(t-q).abs().sum(1).mean()),
                   mean_py=float(t[gt].mean()), rival_changed=int(diff.sum()),
                   changed=int((q.argmax(1)!=t.argmax(1)).sum()))


if __name__=='__main__':
    from cv import run
    run(Path(sys.argv[1]), sys.argv[3:] or MODES, tuple(map(int, sys.argv[2].split(','))), recipe)
