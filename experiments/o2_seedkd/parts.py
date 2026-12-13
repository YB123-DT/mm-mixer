"""Reuse the archived O2 training path and vary only supervision."""
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import kd

MODES = ('K3', 'K4', 'K5', 'K6T', 'K6N')


def split_kl(z, q, y):
    mask = F.one_hot(y, z.size(1)).bool()
    rest = lambda a: a[~mask].reshape(len(y), -1)
    zr, qr = rest(z), rest(q)
    mass = qr.sum(1)
    binary = torch.stack((z[mask], zr.logsumexp(1)), 1)
    target = torch.stack((q[mask], mass), 1)
    t = F.kl_div(binary.log_softmax(1), target, reduction='batchmean')
    conditional = qr / mass[:, None].clamp_min(1e-30)
    n = (mass * F.kl_div(zr.log_softmax(1), conditional, reduction='none').sum(1)).mean()
    return t, n


def objective(kind):
    def loss(out, labels, auxiliary_weight, class_weights=None):
        assert class_weights is None
        mask, q = out['target']
        z, y = out['logits'][mask], labels[mask]
        terms = split_kl(z, q, y)
        return {'loss': .7 * F.cross_entropy(z, y) + .3 * terms[int(kind=='K6N')]}
    return loss


def prepare(ds):
    config = kd.setup(ds, 0)
    pools, hashes = [], {}
    for folder in ('s0','s1','s42','multi'):
        path = Path('source')/folder/f'{ds}.pt'
        meta = kd.read(path.with_suffix('.json'))
        assert kd.digest(path) == meta['cache']
        hashes[folder] = meta
        cache = torch.load(path, map_location='cpu', weights_only=False)
        assert list(cache) == config['train_dialogue_ids']
        pools.append(cache)
    assert hashes['multi']['teachers'] == {str(s):hashes[f's{s}']['teachers'][str(s)] for s in kd.SEEDS}
    bank = {k:{} for k in MODES}
    fallback = 0
    for key, (q, y) in pools[-1].items():
        assert all(torch.equal(pool[key][1], y) for pool in pools)
        p = torch.stack([pool[key][0] for pool in pools[:3]], 1)
        torch.testing.assert_close(p.mean(1), q)
        truth = F.one_hot(y,q.size(1)).float()
        w = (p*truth[:,None,:]).sum(-1)
        keep = p.argmax(-1).eq(y[:,None])
        fallback += int((~keep.any(1)).sum())
        supported = (F.normalize(w,p=1,dim=1)[:,:,None]*p).sum(1)
        chosen = (p*keep[:,:,None]).sum(1)/keep.sum(1,keepdim=True).clamp_min(1)
        chosen = torch.where(keep.any(1,keepdim=True),chosen,truth)
        assert chosen.argmax(1).eq(y).all()
        for mode, value in zip(MODES, (torch.full_like(q,1/q.size(1)), supported,chosen,q,q)):
            assert value.isfinite().all() and value.min() >= 0
            torch.testing.assert_close(value.sum(1),torch.ones(len(y)))
            bank[mode][key] = (value,y)
    for mode in MODES:
        dest = Path(mode)/f'{ds}.pt'
        torch.save(bank[mode],dest)
        meta = dict(mode=mode,cache=kd.digest(dest),sources=hashes,all_wrong=fallback)
        dest.with_suffix('.json').write_text(json.dumps(meta))
    print(ds,'fallback',fallback,flush=True)


def check(ds):
    for mode in MODES:
        os.chdir(mode)
        kd.ALPHA = .1 if mode=='K3' else .3
        kd.run('check',ds,0)
        os.chdir('..')
    cfg = kd.setup(ds,0)
    batch = next(iter(kd.loader(cfg,'train')))
    cache = torch.load(f'K6T/{ds}.pt',map_location='cpu',weights_only=False)
    q = torch.cat([cache[i][0] for i in batch['dialogue_ids']])
    z = kd.train.build_model(kd.train.MixerConfig(**cfg['model']))(batch)['logits']
    mask = batch['umask']
    out = dict(target=(mask,q),logits=z)
    losses = [objective(k)(out,batch['labels'],0)['loss'] for k in MODES[-2:]]
    ce = F.cross_entropy(z[mask],batch['labels'][mask])
    full = kd.distill(out,batch['labels'],0)['loss']
    combined = sum(losses)-.7*ce
    torch.testing.assert_close(combined,full)
    grads = [torch.autograd.grad(l,z,retain_graph=True)[0] for l in losses+[combined,full]]
    assert all(g.isfinite().all() and not g[~mask].any() and g.abs().sum()>0 for g in grads)
    torch.testing.assert_close(grads[-2],grads[-1],atol=1e-7,rtol=1e-5)
    print(ds,'KL and gradients verified',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='prepare':
        for dataset in ('iemocap','meld'):
            prepare(dataset)
            check(dataset)
    else:
        action, mode, ds, seed = sys.argv[1:]
        assert mode in MODES
        os.chdir(mode)
        kd.ALPHA = .1 if mode=='K3' else .3
        if mode.startswith('K6'):
            kd.distill = objective(mode)
        kd.run(action,ds,int(seed))
