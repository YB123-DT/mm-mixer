"""When can a single primary label replace the rival distribution?"""
from pathlib import Path
import sys
import torch
from torch.nn.functional import one_hot
from targets import shuffled
from decompose import decompose

MODES = ('clearonly', 'clearmean', 'clearrandom', 'skill', 'skillshuffle', 'skillshare')


def class_skill(y, observed, predicted, keep, lengths):
    """Brier advantage over a nested leave-dialogue-out reference, per (dialogue, class)."""
    d = len(lengths)
    c = observed.shape[1]
    dialog = torch.arange(d).repeat_interleave(torch.as_tensor(lengths))
    assert len(y)==len(dialog)
    out = torch.zeros(d, c, dtype=torch.double)
    for k in range(c):
        rows = (y==k) & keep
        a, t = observed[rows].double(), predicted[rows].double()
        index = dialog[rows]
        counts = torch.bincount(index, minlength=d).double()
        assert (counts>0).sum() >= 3, 'need three dialogues with eligible rivals per class'
        sums = a.new_zeros(d,c).index_add_(0,index,a)
        # Reference for validating group j after excluding d_i throughout.
        # Cell (i,j) uses only dialogs outside i and j. The diagonal is discarded.
        others = counts.sum()-counts
        num = others[:,None]-counts[None,:]
        num.fill_diagonal_(1)
        ref = (sums.sum(0)-sums[:,None,:]-sums[None,:,:])/num.unsqueeze(2)
        # Squared error advantage cancels ||observed||^2 exactly.
        err_t = (t.square()-2*t*a).sum(1)
        per_group = a.new_zeros(d).index_add_(0,index,err_t)
        gain = ref.square().sum(2)*counts[None,:]-2*(ref*sums[None,:,:]).sum(2)-per_group
        gain.fill_diagonal_(0)
        out[:,k] = gain.sum(1)/others
    assert torch.isfinite(out).all()
    return out[dialog,y]


def conditional(a, gt):
    r = a.masked_fill(gt,0)
    return r/r.sum(1,keepdim=True).clamp_min(1e-25)


def recipe(b, mode):
    if mode not in MODES:
        raise ValueError(mode)
    y = b['y']
    q = b['p'].mean(1)
    gt = one_hot(y,q.shape[1]).bool()
    use = b['valid'] & (b['h'].sum(1)>0)
    marked = use & (b['h'].masked_fill(gt,0).sum(1)>0)
    clear = use & ~marked
    base = decompose(b,'identity')[0]
    info = dict(method=mode, n=len(y), clear=int(clear.sum()), marked=int(marked.sum()))
    if mode.startswith('skill'):
        v = decompose(b,'human')[0]
        score = class_skill(y,conditional(v,gt),conditional(q,gt),marked,b['lengths'])
        chosen = (score>0) & marked
        if mode=='skillshuffle':
            chosen = shuffled(chosen,q,y,marked)
        weight = chosen.float()
        if mode=='skillshare':
            weight = marked.float()*weight[marked].mean()
        info.update(teacher_rows=int(chosen.sum()),by_class=y[chosen].bincount(minlength=q.shape[1]).tolist())
        w = weight[:,None]
        t = w*base + (1-w)*v
    else:
        hard = shuffled(clear,q,y,use) if mode=='clearrandom' else clear
        assert torch.equal(y[hard].bincount(),y[clear].bincount())
        src = q if mode=='clearmean' else base
        t = torch.where(hard[:,None],gt.float(),src)
        info.update(overlap=int((hard&clear).sum()))
    assert torch.equal(t[~use],q[~use]) and torch.isfinite(t).all() and t.min()>=0
    torch.testing.assert_close(t.sum(1),torch.ones_like(y).float(),atol=1e-6,rtol=0)
    info.update(mean_py=float(t[gt].mean()),tv=float(.5*(t-q).abs().sum(1).mean()))
    return t, info


if __name__=='__main__':
    from cv import run
    run(Path(sys.argv[1]),sys.argv[3:] or MODES,tuple(map(int,sys.argv[2].split(','))),recipe)
