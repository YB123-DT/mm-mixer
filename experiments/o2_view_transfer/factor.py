"""Disentangle a change in primary mass from a change in conditional rivals."""
from pathlib import Path
import json
import sys

import torch
from torch.nn.functional import one_hot

from specialist import run, ROOT, views
from transfer import sha, baseline, check_batch

SOURCE = Path('../O2_ViewTransfer_20261215')
CSS = Path('../O2_CSSViews_20261215')
ARCHIVE = Path('../O2_KDHigh_20261213')
MODES = ('mass', 'rivals')


@torch.no_grad()
def combine(mass, rivals, y):
    """Take P(y) from mass and P(c | c != y) from rivals."""
    assert mass.shape == rivals.shape and y.shape == mass.shape[:1] and mass.ndim == 2
    for probs in (mass, rivals):
        assert torch.isfinite(probs).all() and probs.min() >= 0 and probs.max() <= 1
        torch.testing.assert_close(probs.sum(1), torch.ones_like(probs[:, 0]))
    hot = one_hot(y, mass.size(1)).bool()
    other = rivals.double().masked_fill(hot, 0)
    denom = other.sum(1, keepdim=True)
    assert (denom > 0).all()
    q = (other / denom * (1 - mass[hot].double())[:, None]).to(mass.dtype)
    q[hot] = mass[hot]
    assert torch.equal(q[hot], mass[hot]) and q.min() >= 0 and q.isfinite().all()
    torch.testing.assert_close(q.sum(1), torch.ones_like(q[:, 0]))
    return q


def inputs(ds):
    if ds in ('f1', 'f4'):
        cfg = views.read(baseline(ds)/'config.json')
        spec = views.read(SOURCE/(ds+'.json'))
        path = SOURCE/f'{ds}_mix.pt'
        assert views.digest(path) == spec['mix']['cache']
        data = run.load(ROOT, ROOT/cfg['pickle'])['train']
        orig = torch.load(SOURCE/(ds+'.pt'), weights_only=True)
        mix = torch.load(path, weights_only=True)
        assert list(orig) == list(mix) == list(data)
        raw = torch.cat(list(orig.values()), 1)
        assert sha(raw) == spec['tav']['probs'] == cfg['target_sha256']
        y = torch.cat([r[-1] for r in data.values()])
        assert sha(y) == spec['labels']
        all_mix = torch.cat(list(mix.values()), 1)
        assert sha(all_mix) == spec['mix']['target']
        assert all(mix[k].shape == (1, len(r[-1]), len(run.LABELS)) for k,r in data.items())
        extra = dict(reference_sha256=cfg['target_sha256'], source_cache=spec['mix']['cache'])
        return raw.mean(0), all_mix[0], y, list(data), [len(r[-1]) for r in data.values()], extra
    assert ds in ('iemocap', 'meld')
    base = ARCHIVE/ds
    cfg = views.read(base/f'base/{ds}_O2_seed0/config.json')
    banks = []
    for path in (base/'T1_A1', CSS/f'{ds}_mix'):
        meta = views.read(path/f'{ds}.json')
        src = path/f'{ds}.pt'
        assert views.digest(src) == meta['cache']
        bank = torch.load(src, map_location='cpu', weights_only=False)
        assert list(bank) == cfg['train_dialogue_ids']
        assert not set(bank).intersection(cfg['test_dialogue_ids'])
        banks.append(bank)
    orig, mix = banks
    assert all(torch.equal(orig[k][1], mix[k][1]) for k in orig)
    assert meta['source_cache'] == views.digest(base/f'T1_A1/{ds}.pt')
    q, y = map(torch.cat, zip(*orig.values()))
    half = torch.cat([p for p,_ in mix.values()])
    return q, half, y, list(orig), [len(v[1]) for v in orig.values()], meta


def prepare(ds):
    base, mix, y, keys, lengths, spec = inputs(ds)
    torch.testing.assert_close(combine(base, base, y), base, atol=2e-7, rtol=0)
    torch.testing.assert_close(combine(mix, mix, y), mix, atol=2e-7, rtol=0)
    for mode, target in [('mass', combine(mix, base, y)), ('rivals', combine(base, mix, y))]:
        d = Path(ds+'_'+mode)
        d.mkdir()
        file = d/f'{ds}.pt'
        info = dict(**spec)
        info.update(method=mode, from_mix='primary' if mode=='mass' else 'nonprimary',
                    true_mass=target[torch.arange(len(y)), y].mean().item())
        if ds.startswith('f'):
            bank = dict(zip(keys, target[None].split(lengths, 1)))
            info['target'] = sha(target)
        else:
            bank = dict(zip(keys, zip(target.split(lengths), y.split(lengths))))
            info['mix_cache'] = spec['cache']
        torch.save(bank, file)
        info['cache'] = views.digest(file)
        (d/f'{ds}.json').write_text(json.dumps(info, indent=2))
        print(ds, mode, len(y), info['true_mass'], flush=True)


def fit(ds, mode, seed):
    import m3
    assert mode in MODES and seed in run.SEEDS and ds in ('f1', 'f4')
    d = Path(ds+'_'+mode)
    meta = views.read(d/f'{ds}.json')
    assert views.digest(d/f'{ds}.pt') == meta['cache'] and meta['method'] == mode
    bank = torch.load(d/f'{ds}.pt', weights_only=True)
    assert sha(torch.cat(list(bank.values()), 1)) == meta['target']
    cfg = views.read(baseline(ds, seed)/'config.json')
    data = run.load(ROOT, ROOT/cfg['pickle'])
    assert list(data['train']) == list(bank) and meta['reference_sha256'] == cfg['target_sha256']
    check_batch(data['train'], bank)
    dest = Path(f'{ds}_{mode}_{seed}')
    dest.mkdir()
    cfg.update(transfer=meta, teacher_count=6, audio_mask=0.)
    m3.train(ds, mode, seed, cfg, data, dest, bank)
    (dest/'verified').touch()


if __name__ == '__main__':
    torch.set_num_threads(1)
    if sys.argv[1] == 'prepare':
        for dataset in sys.argv[2:]:
            prepare(dataset)
    else:
        ds, mode, seed = sys.argv[1:]
        fit(ds, mode, int(seed))
