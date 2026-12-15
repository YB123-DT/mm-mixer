"""Test whether the independent TV training can be omitted on either M3ED input set."""
import json
from pathlib import Path
import sys

import torch

from specialist import ROOT, run, soft, views, load_models, evaluate, save
from transfer import baseline, build, sha, check_batch


def prepare(ds, cfg, data):
    models, hashes, _ = load_models(ds, cfg, False)
    prev = Path('../O2_ViewTransfer_20261215')
    assert hashes == views.read(prev/f'{ds}.json')['tav']['weights']
    for m in models:
        m.cuda()
    p = soft(models, data['train'], False, 'cuda')
    assert sha(p) == cfg['target_sha256']
    t = soft(models, data['train'], True, 'cuda')
    q = build(p, t, 'mix')
    lengths = [len(r[-1]) for r in data['train'].values()]
    dest = Path('reuse.pt')
    torch.save(dict(zip(data['train'],q.unsqueeze(0).split(lengths, 1))), dest)
    Path('reuse.json').write_text(json.dumps(dict(target=sha(q),cache=views.digest(dest),
        weights=hashes,tv_prob=sha(t),tav_prob=sha(p)), indent=2))
    audit = []
    for split in ('val','test'):
        rows = data[split]
        y = torch.cat([r[-1] for r in rows.values()])
        full, _, gt = torch.load(prev/f'{ds}_{split}.private',weights_only=True)
        assert torch.equal(y, gt)
        tv = soft([m.cpu() for m in models], rows, True)
        audit.extend(evaluate(ds,split,y,full,tv))
    save(f'{ds}_reuse_ensemble.csv',audit)


def train(ds, seed, cfg, data):
    import m3
    assert seed in run.SEEDS
    meta = views.read(Path('reuse.json'))
    assert meta['tav_prob'] == cfg['target_sha256']
    assert views.digest(Path('reuse.pt')) == meta['cache']
    bank = torch.load('reuse.pt',weights_only=True)
    assert sha(torch.cat(list(bank.values()),1)) == meta['target'] and list(bank) == list(data['train'])
    check_batch(data['train'],bank)
    dest = Path(f'{ds}_reuse_{seed}')
    dest.mkdir()
    cfg.update(transfer=meta,teacher_count=3,audio_mask=0.,tv_share=.5,independent_tv=False)
    m3.train(ds,'reuse',seed,cfg,data,dest,bank)
    (dest/'verified').touch()


if __name__ == '__main__':
    torch.set_num_threads(1)
    mode, seed = sys.argv[1], int(sys.argv[2])
    ds = sys.argv[3] if len(sys.argv) == 4 else 'f4'
    assert ds in ('f1', 'f4')
    cfg = views.read(baseline(ds,seed)/'config.json')
    assert (cfg['kd_weight'],cfg['temperature'],cfg['seed']) == (1.,1.,seed)
    data = run.load(ROOT,ROOT/cfg['pickle'])
    if mode == 'cache':
        prepare(ds, cfg, data)
    else:
        assert mode == 'student'
        train(ds,seed,cfg,data)
