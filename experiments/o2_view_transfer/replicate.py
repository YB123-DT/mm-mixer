"""Confirm the TAV + TV contrast on files 2/3 using the archived 50-epoch setup."""
import json
import os
from pathlib import Path
import sys

import torch

from feature_check import data_for
from specialist import ORIGINAL, load_models, run, soft, views
from transfer import build, check_batch, sha


def load(ds):
    assert ds in ('f2', 'f3')
    cfg, data = data_for(ds)
    assert cfg['selection'] == 'val_wf1'
    assert (cfg['epochs'],cfg['batch_size'],cfg['temperature'],cfg['kd_weight'],
            cfg['lr'],cfg['dropout'],cfg['wd']) == (50,32,1.,1.,6.25e-5,.4,1e-4)
    return cfg, data


def without_audio(data):
    for rows in data.values():
        for row in rows.values():
            assert row[1].shape[1] == 1024
            row[1].zero_()


def tv(seed):
    # Verify the complete inputs are identical after masking. Fit this same job once.
    cfg, data = load('f2')
    cfg3, other = load('f3')
    without_audio(data)
    without_audio(other)
    assert {k:v for k,v in cfg.items() if k not in ('pickle','sha256')} == {
        k:v for k,v in cfg3.items() if k not in ('pickle','sha256')}
    for split, rows in data.items():
        assert list(rows) == list(other[split])
        for k, xs in rows.items():
            assert all(torch.equal(x,y) for x,y in zip(xs, other[split][k]))
    del other
    dest = Path(f'tv_{seed}')
    dest.mkdir()
    cfg.update(seed=seed, inputs='TV', same_after_mask=cfg3['sha256'], kd_weight=0.,
               gpu=os.environ['CUDA_VISIBLE_DEVICES'])
    (dest/'config.json').write_text(json.dumps(cfg, indent=2))
    net = run.fit(data, None, seed, 'cuda', 50, dest, kd_weight=0., evaluate_test=False)
    record = views.read(dest/'metrics.json')
    assert 'test' not in record and len(record['val']) == 50
    assert run.score(net,data['val'],'cuda') == record['val'][record['epoch']-1]
    (dest/'verified').touch()


def targets(ds):
    cfg, data = load(ds)
    full, weights, _ = load_models(ds, cfg, False)
    tvs, tv_hash = [], []
    for s in run.SEEDS:
        path = Path(f'tv_{s}')
        assert (path/'verified').exists()
        record = views.read(path/'config.json')
        assert cfg['sha256'] == record['sha256' if ds=='f2' else 'same_after_mask']
        model = run.O2('m3ed')
        model.load_state_dict(torch.load(path/'best.pt', map_location='cpu', weights_only=True))
        tvs.append(model.cuda().eval())
        tv_hash.append(views.digest(path/'best.pt'))
    rows = data['train']
    full_p = soft([m.cuda() for m in full],rows,False,'cuda')
    tv_p = soft(tvs,rows,True,'cuda')
    assert full_p.shape == tv_p.shape == (3,17427,7)
    lengths = [len(r[-1]) for r in rows.values()]
    for mode, p in [('mean',full_p), ('mix',build(full_p,tv_p,'mix')[None])]:
        target = dict(zip(rows,p.split(lengths,1)))
        file = Path(ds+'.pt' if mode=='mean' else ds+'_mix.pt')
        torch.save(target,file)
        info = dict(feature=cfg['sha256'], cache=views.digest(file), target=sha(p),
                    full=weights, tv=tv_hash if mode=='mix' else [],
                    reference_sha256=sha(full_p))
        file.with_suffix('.json').write_text(json.dumps(info, indent=2))
    check_batch(rows, target)


def student(ds, mode, seed):
    import m3
    cfg, data = load(ds)
    source = Path(ds+'.pt' if mode=='mean' else ds+'_mix.pt')
    meta = views.read(source.with_suffix('.json'))
    assert meta['feature'] == cfg['sha256'] and views.digest(source) == meta['cache']
    targets = torch.load(source, weights_only=True)
    assert list(targets) == list(data['train'])
    assert sha(torch.cat(list(targets.values()), 1)) == meta['target']
    cfg.update(target_sha256=meta['reference_sha256'], transfer=meta,
               teacher_count=3 if mode=='mean' else 6)
    dest = Path(f'{ds}_{mode}_{seed}')
    dest.mkdir()
    # The reference averages the three probabilities on GPU, after padding.
    check_batch(data['train'], {k:p.mean(0,keepdim=True) for k,p in targets.items()})
    assert m3.run is run
    m3.train(ds,mode,seed,cfg,data,dest,targets,
             loss_fn=run.mixed_kd if mode=='mean' else None)
    new = views.read(dest/'metrics.json')
    assert new['selection']=='val_wf1'
    if mode=='mean':
        old = views.read(ORIGINAL/ds/f'kd_{seed}/metrics.json')
        assert new['epoch'] == old['epoch'] and new['test'] == old['test']
        assert [r['wf1'] for r in new['val']] == [r['wf1'] for r in old['val']]
    (dest/'verified').touch()


if __name__=='__main__':
    torch.set_num_threads(1)
    ds, mode, seed = sys.argv[1:]
    seed = int(seed)
    assert seed in run.SEEDS
    if mode=='tv':
        assert ds=='both'
        tv(seed)
    elif mode=='cache':
        targets(ds)
    else:
        assert mode in ('mean','mix')
        student(ds,mode,seed)
