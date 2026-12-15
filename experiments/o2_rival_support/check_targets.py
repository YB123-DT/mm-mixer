"""Check the actual full-run targets against their intended formulas and per-seed digests."""
from hashlib import sha256
from pathlib import Path
import csv
import json

import torch
from torch.nn.functional import one_hot

from clear import MODES as CLEAR, recipe as clear_target
from joint import MODES as CO, load_pairs
from targets import shuffled


def read(path):
    return json.loads(path.read_text())


def stored(d, mode, b):
    group = 'Coannotation' if mode in CO else 'Clear' if mode in CLEAR else 'SupportFull'
    parent = Path(f'../O2_{group}_20261215')
    folder = parent / f'{d}_{mode}'
    cache = folder / f'{d}.pt'
    digest = sha256(cache.read_bytes()).hexdigest()
    info = read(folder / f'{d}.json')
    assert digest == info['cache'] and info['method'] == mode
    for seed in (0, 1, 42):
        job = parent / f'{d}_{mode}_{seed}'
        assert (job / 'verified').is_file() and (job / f'{d}.pt').samefile(cache)
        if d == 'iemocap':
            cfg = read(job / f'runs/iemocap_O2_seed{seed}/config.json')['training']
            assert cfg['kd_meta']['cache'] == digest and cfg['kd_alpha'] == 1
        else:
            cfg = read(job / 'config.json')
            teacher = b['p'].transpose(0, 1).contiguous().numpy().tobytes()
            assert cfg['target_sha256'] == sha256(teacher).hexdigest()
            assert cfg['conditional']['cache'] == digest and cfg['kd_weight'] == 1
            assert cfg['exposure'] == [0] * 50
        assert cfg['seed'] == seed
    raw = torch.load(cache, weights_only=False, map_location='cpu')
    assert list(raw) == b['keys']
    if d == 'iemocap':
        probs, truth = zip(*raw.values())
        assert torch.equal(torch.cat(truth), b['y'])
        return torch.cat(probs), digest
    return torch.cat(list(raw.values()), dim=1).squeeze(0), digest


def audit(d):
    b = torch.load(d + '.bundle', weights_only=False, map_location='cpu')
    q, y, valid, h = b['p'].mean(1), b['y'], b['valid'], b['h']
    gt = one_hot(y, q.size(1)).bool()
    assert (h[gt][valid] > 0).all()
    vote = torch.where(valid[:, None], h / h.sum(1, keepdim=True).clamp_min(1e-12), q)
    co, ex, _ = load_pairs(b, Path('.'))
    has = (co + ex > 0) & valid
    clear = valid & ~has
    assert torch.equal(vote[clear], gt[clear].float())
    pool = (vote + q).masked_fill(gt, 0)
    mass = q.masked_fill(gt, 0).sum(1, keepdim=True)
    projected = torch.where(gt, q, mass * pool / pool.sum(1, keepdim=True).clamp_min(1e-25))
    identity = torch.where(has[:, None], projected, q)
    joint = co.float() / (co + ex).clamp_min(1)

    def mix(w):
        return identity + w[:, None] * (vote - identity)

    expected = {
        'identity': identity, 'human': vote, 'joint': mix(joint),
        'unanimous': mix(joint + clear), 'reverse': mix(has.float() - joint),
        'reassign': mix(shuffled(joint, q, y, has)),
        'clearonly': mix(clear.float()), 'clearmean': torch.where(clear[:, None], vote, q),
        'clearrandom': torch.where(shuffled(clear, q, y, valid)[:, None], gt.float(), identity),
    }
    for mode in CLEAR:
        if mode.startswith('skill'):
            expected[mode] = clear_target(b, mode)[0]
    for mode, ref in expected.items():
        t, digest = stored(d, mode, b)
        assert torch.isfinite(t).all() and t.min() >= 0 and torch.equal(t[~valid], q[~valid])
        torch.testing.assert_close(t.sum(1), torch.ones(len(t)), atol=1e-6, rtol=0)
        torch.testing.assert_close(t, ref, atol=3e-7, rtol=0)
        changed = (t.argmax(1) != q.argmax(1))
        correct = q.argmax(1) == y
        yield [d, mode, len(y), int(clear.sum()), int(has.sum()), int((~valid).sum()),
               float(t[gt].double().mean()), int(((t[gt] - q[gt]).abs() > 1e-6).sum()),
               int(changed.sum()), int((correct & changed).sum()),
               int((~correct & (t.argmax(1) == y)).sum()), digest]


if __name__ == '__main__':
    output = [row for d in ('iemocap', 'f4') for row in audit(d)]
    assert len(output) == 24
    with open('target_audit.csv', 'w') as stream:
        w = csv.writer(stream, lineterminator='\n')
        w.writerow('dataset mode n no_rival with_rival unmapped true_prob changed_y_prob '
                   'changed_top lost_top corrected_top target_sha256'.split())
        w.writerows(output)
    print(len(output), 'target files verified for all three student seeds')
