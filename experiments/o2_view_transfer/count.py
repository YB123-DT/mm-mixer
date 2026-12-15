"""Match six full teachers against three full and three independently fitted TV teachers."""
from pathlib import Path
import json
import os
import sys

import torch

from transfer import baseline, check_batch, sha
from specialist import ROOT, load_models, run, soft, views

EXTRA = (2, 3, 4)
DS = 'f4'
PREV = Path('../O2_ViewTransfer_20261215')


def fit_teacher(seed, data, cfg):
    assert seed in EXTRA
    dest = Path(f'extra_{seed}')
    dest.mkdir()
    cfg.update(gpu=os.environ['CUDA_VISIBLE_DEVICES'], seed=seed, kd_weight=0.,
               selection='val_wf1', diagnostic='count_control_ce')
    for k in ('target_sha256', 'temperature'):
        cfg.pop(k, None)
    (dest/'config.json').write_text(json.dumps(cfg, indent=2))
    run.fit(data, None, seed, 'cuda', 50, dest, evaluate_test=False, kd_weight=0.)
    record = views.read(dest/'metrics.json')
    assert 'test' not in record
    assert len(record['val']) == 50 and record['epoch'] == 1+max(range(50), key=lambda i:record['val'][i]['wf1'])
    (dest/'verified').touch()


def cache(data, cfg):
    rows = data['train']
    prev = views.read(PREV/'f4.json')
    assert cfg['sha256'] == prev['feature']
    bank = torch.load(PREV/'f4.pt', weights_only=True)
    assert list(bank) == list(rows) and sha(torch.cat([r[-1] for r in rows.values()])) == prev['labels']
    p = torch.cat(list(bank.values()), 1)
    assert sha(p) == cfg['target_sha256'] == prev['tav']['probs']
    models, hashes, _ = load_models(DS, cfg, True)
    assert hashes == prev['tv']['weights']
    tv = soft([m.cuda() for m in models], rows, True, 'cuda')
    assert sha(tv) == prev['tv']['probs']
    other, extra_hashes = [], []
    for seed in EXTRA:
        d = Path(f'extra_{seed}')
        assert (d/'verified').exists()
        c = views.read(d/'config.json')
        assert all(c[k] == cfg[k] for k in ('lr','batch_size','epochs','wd','dropout','pickle','sha256','selection'))
        net = run.O2('m3ed')
        net.load_state_dict(torch.load(d/'best.pt', map_location='cpu', weights_only=True))
        other.append(net.cuda().eval())
        extra_hashes.append(views.digest(d/'best.pt'))
    assert len(set(prev['tav']['weights'] + extra_hashes)) == 6
    additional = soft(other, rows, False, 'cuda')
    assert p.shape == additional.shape == tv.shape
    meta = dict(extra=extra_hashes, extra_seeds=EXTRA, extra_probs=sha(additional),
                tv=prev['tv'], tav=prev['tav'])
    lengths = [len(r[-1]) for r in rows.values()]
    for key, q in [('six', .5*(p.mean(0)+additional.mean(0))), ('tvonly', tv.mean(0))]:
        torch.testing.assert_close(q.sum(1), torch.ones(len(q)))
        assert q.isfinite().all() and q.min() >= 0
        dest = Path(f'{key}.pt')
        torch.save(dict(zip(rows, q[None].split(lengths, 1))), dest)
        meta[key] = dict(target=sha(q), cache=views.digest(dest))
    Path('controls.json').write_text(json.dumps(meta, indent=2))


def fit_student(mode, seed, data, cfg):
    import m3
    assert mode in ('six', 'tvonly') and seed in run.SEEDS
    meta = views.read(Path('controls.json'))[mode]
    path = Path(mode+'.pt')
    assert views.digest(path) == meta['cache']
    bank = torch.load(path, weights_only=True)
    assert sha(torch.cat(list(bank.values()), 1)) == meta['target']
    assert list(bank) == list(data['train'])
    check_batch(data['train'], bank)
    dest = Path(f'f4_{mode}_{seed}')
    dest.mkdir()
    cfg.update(transfer=meta, teacher_count=6 if mode == 'six' else 3,
               audio_mask=0., tv_share=0. if mode == 'six' else 1.)
    m3.train(DS, mode, seed, cfg, data, dest, bank)
    (dest/'verified').touch()


if __name__ == '__main__':
    torch.set_num_threads(1)
    action, s = sys.argv[1], int(sys.argv[2])
    cfg = views.read(baseline(DS, s if s in run.SEEDS else 0)/'config.json')
    assert (cfg['epochs'], cfg['lr'], cfg['batch_size'], cfg['dropout'], cfg['selection']) == (50,6.25e-5,32,.4,'val_wf1')
    data = run.load(ROOT, ROOT/cfg['pickle'])
    if action == 'extra':
        fit_teacher(s, data, cfg)
    elif action == 'cache':
        cache(data, cfg)
    else:
        fit_student(action, s, data, cfg)
