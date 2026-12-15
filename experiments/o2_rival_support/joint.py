"""Distinguish a rival co-selected with the class from a vote by a dissenting rater."""
from pathlib import Path
from hashlib import sha256
import sys
import torch
from torch.nn.functional import one_hot
from decompose import decompose
from targets import shuffled

MODES = ('joint', 'reverse', 'reassign', 'unanimous')


def load_pairs(b, root):
    stem = 'f4' if b['h'].size(1)==7 else 'iemocap'
    file = root/(stem+'.pairs')
    bank = torch.load(file, weights_only=True)
    keys, lengths = bank['keys'], b['lengths']
    if keys == b['keys']:
        ids = torch.arange(len(b['y']))
    else:
        assert stem=='iemocap'
        whole = torch.load(root/(stem+'.bundle'), weights_only=False)
        assert whole['keys']==keys and len(b['keys'])==len(set(b['keys']))
        parts = dict(zip(keys,torch.arange(len(bank['y'])).split(whole['lengths'])))
        assert set(b['keys']) < set(keys)
        assert [len(parts[k]) for k in b['keys']] == lengths
        ids = torch.cat([parts[k] for k in b['keys']])
    assert torch.equal(bank['y'][ids],b['y'])
    counts = bank['counts'][ids]
    assert torch.equal(counts[:,1:] / counts[:,:1], b['h'])
    gt = one_hot(b['y'],b['h'].size(1)).bool()
    co, ex = (bank[k][ids] for k in ('co','exclusive'))
    assert torch.equal(co+ex, counts[:,1:].masked_fill(gt,0)*b['valid'][:,None])
    return co.sum(1), ex.sum(1), sha256(file.read_bytes()).hexdigest()


def blend(b, co, ex, mode):
    if mode not in MODES:
        raise ValueError(mode)
    assert co.shape == ex.shape == b['y'].shape and co.min()>=0 and ex.min()>=0
    base = decompose(b,'identity')[0]
    votes = decompose(b,'human')[0]
    q = b['p'].mean(1)
    eligible = (co+ex>0) & b['valid']
    weight = co.float() / (co+ex).clamp_min(1)
    if mode == 'reverse':
        weight = 1-weight
    elif mode == 'reassign':
        changed = shuffled(weight,q,b['y'],eligible)
        assert torch.equal(weight.sort().values,changed.sort().values)
        weight = changed
    weight = torch.where(eligible,weight,torch.full_like(weight,float(mode=='unanimous')))
    weight = weight*b['valid']
    w = weight[:,None]
    t = (1-w)*base + w*votes
    assert torch.equal(t[~b['valid']],q[~b['valid']])
    assert torch.equal(t[weight==0],base[weight==0]) and torch.equal(t[weight==1],votes[weight==1])
    torch.testing.assert_close(t.sum(1),torch.ones_like(weight),atol=1e-6,rtol=0)
    assert t.min()>=0 and torch.isfinite(t).all()
    return t, weight


def recipe(b, mode, root=Path('.')):
    co, ex, digest = load_pairs(b,root)
    t,w = blend(b,co,ex,mode)
    return t,dict(method=mode, n=len(w), pair_source=digest, mean_vote_weight=float(w.mean()),
                  zero=int((w==0).sum()), full=int((w==1).sum()), partial=int(((w>0)&(w<1)).sum()),
                  mean_py=float(t[torch.arange(len(w)),b['y']].mean()))


if __name__=='__main__':
    from cv import run
    run(Path(sys.argv[1]),sys.argv[3:] or MODES,tuple(map(int,sys.argv[2].split(','))),recipe)
