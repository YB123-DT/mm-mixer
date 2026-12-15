"""One factor at a time: alternate-view targets or a student-side mask."""
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.nn.utils.rnn import pad_sequence

from specialist import run, ROOT, load_models, soft, views

MODES = ('mix', 'mask')


def sha(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def mask_input(batch, key, generator, rate=.30):
    active = torch.stack([batch[m].norm(dim=-1) > 1e-6 for m in 'tav'], -1)
    if 'physical_available' in batch:
        active &= batch['physical_available'].bool()
    k = 'tav'.index(key)
    eligible = batch['umask'].bool() & active[..., k] & (active.sum(-1) >= 2)
    draw = torch.rand(eligible.shape, device=eligible.device, generator=generator)
    remove = eligible & (draw < rate)
    res = dict(batch)
    res[key] = batch[key].masked_fill(remove[..., None], 0.)
    if 'physical_available' in res:
        res['physical_available'] = batch['physical_available'].clone()
        res['physical_available'][..., k] &= ~remove
    return res, int(eligible.sum()), int(remove.sum())


def build(p, t, mode):
    assert p.shape == t.shape and p.shape[0] == 3 and p.ndim == 3
    if mode == 'mask':
        q = p.mean(0)
    elif mode == 'mix':
        q = .5*(p.mean(0)+t.mean(0))
    else:
        raise ValueError(mode)
    torch.testing.assert_close(q.sum(-1), torch.ones_like(q[..., 0]))
    assert q.isfinite().all() and q.min() >= 0
    return q.detach()


def baseline(ds, seed=0):
    return Path(f'../O2_M3ED_{ds.upper()}Peak_20261214/peak1.0_{seed}')


@torch.no_grad()
def prepare(ds):
    cfg = views.read(baseline(ds)/'config.json')
    rows = run.load(ROOT, ROOT/cfg['pickle'])['train']
    record = {'feature': cfg['sha256'], 'seeds': run.SEEDS}
    predictions = []
    for tv, label in ((False, 'tav'), (True, 'tv')):
        models, hashes, metrics = load_models(ds, cfg, tv)
        p = soft([net.cuda() for net in models], rows, tv, 'cuda')
        assert p.shape == (3,17427,7)
        record[label] = {'weights': hashes, 'epochs': [r['epoch'] for r in metrics], 'probs': sha(p)}
        if not tv:
            assert record[label]['probs'] == cfg['target_sha256']
        predictions.append(p)
    lengths = [len(r[-1]) for r in rows.values()]
    torch.save(dict(zip(rows, predictions[0].split(lengths, 1))), ds+".pt")
    for mode in MODES:
        q = build(*predictions, mode)
        targets = dict(zip(rows, q.unsqueeze(0).split(lengths, 1)))
        path = Path(f'{ds}_{mode}.pt')
        torch.save(targets, path)
        record[mode] = {'cache': views.digest(path), 'target': sha(q)}
    y = torch.cat([r[-1] for r in rows.values()])
    record['labels'] = sha(y)
    Path(f'{ds}.json').write_text(json.dumps(record, indent=2))
    print(ds, len(y), cfg['target_sha256'], flush=True)


def check_batch(rows, bank):
    keys, batch = next(run.batches(rows, 'cpu'))
    target = pad_sequence([bank[k].transpose(0, 1) for k in keys], batch_first=True)
    z = torch.randn_like(target[:, :, 0], requires_grad=True)
    valid = batch['umask']
    loss = run.mixed_kd(z, batch['y'], target.permute(2, 0, 1, 3), valid, 1.)
    grad = torch.autograd.grad(loss, z)[0]
    torch.testing.assert_close(grad[valid], (z[valid].softmax(-1)-target[:, :, 0][valid])/valid.sum())
    assert not grad[~valid].any()


def train(ds, mode, seed):
    import m3
    assert mode in MODES and seed in run.SEEDS
    summary = views.read(Path(ds+'.json'))
    path = Path(f'{ds}_{mode}.pt')
    assert views.digest(path) == summary[mode]['cache']
    cfg = views.read(baseline(ds, seed)/'config.json')
    assert cfg['target_sha256'] == summary['tav']['probs']
    assert cfg['sha256'] == summary['feature'] and cfg['selection'] == 'val_wf1'
    assert (cfg['lr'], cfg['epochs'], cfg['batch_size'], cfg['dropout'], cfg['temperature'], cfg['kd_weight']) == (
        6.25e-5, 50, 32, .4, 1., 1.)
    data = run.load(ROOT, ROOT/cfg['pickle'])
    bank = torch.load(path, map_location='cpu', weights_only=True)
    assert list(bank) == list(data['train'])
    assert sha(torch.cat([r[-1] for r in data['train'].values()])) == summary['labels']
    assert sha(torch.cat(list(bank.values()), 1)) == summary[mode]['target']
    for k, row in data['train'].items():
        assert bank[k].shape == (1, len(row[-1]), 7)
    check_batch(data['train'], bank)
    dest = Path(f'{ds}_{mode}_{seed}')
    dest.mkdir()
    cfg.update(transfer=summary[mode],
               reference_sha256=summary['tav']['probs'], tv_share=.5 if mode == 'mix' else 0.,
               audio_mask=.30 if mode == 'mask' else 0., mask_rng=20261215+seed)
    counts = [0, 0]
    if mode == 'mask':
        rng = torch.Generator(device='cuda').manual_seed(cfg['mask_rng'])
        orig = run.batches

        def masked(rows, device, shuffle=False, batch_size=32):
            for keys, b in orig(rows, device, shuffle, batch_size):
                if rows is data['train']:
                    assert shuffle
                    b, n, dropped = mask_input(b, 'a', rng)
                    counts[0] += n
                    counts[1] += dropped
                yield keys, b

        run.batches = masked
    assert m3.run is run
    # Reuse the archived, hash-checked reference bank for the training harness.
    # The separate fixed bank is the only supervision used in this run.
    m3.train(ds, mode, seed, cfg, data, dest, bank)
    assert (mode != 'mask' and sum(counts) == 0) or (mode == 'mask' and 0 < counts[1] < counts[0])
    (dest/'mask.json').write_text(json.dumps(dict(eligible=counts[0], removed=counts[1])))
    (dest/'verified').touch()


if __name__ == '__main__':
    torch.set_num_threads(1)
    action, name = sys.argv[1:3]
    assert name in ('f1', 'f4')
    if action == 'prepare':
        prepare(name)
    elif action == 'train':
        train(name, sys.argv[3], int(sys.argv[4]))
    else:
        raise ValueError(action)
