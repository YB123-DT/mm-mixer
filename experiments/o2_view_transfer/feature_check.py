"""Within-file diagnostic of audio and text removal on the four M3ED training/validation splits."""
from pathlib import Path
import sys

import numpy as np
import torch

from specialist import ROOT, ORIGINAL, load_models, run, soft, views, evaluate, save


def data_for(ds):
    cfg = views.read(ORIGINAL/ds/'config.json')
    return cfg, run.load(ROOT, ROOT/cfg['pickle'])


def compare():
    """Compare arrays separately from inference. No array is copied across model inputs."""
    rows = []
    for a, b in [('f1', 'f4'), ('f2', 'f3'), ('f3', 'f4')]:
        _, left = data_for(a)
        _, right = data_for(b)
        for part in run.SPLITS:
            x, y = left[part], right[part]
            assert list(x) == list(y)
            counts = {name: sum(torch.equal(x[k][j], y[k][j]) for k in x)
                      for j, name in enumerate(['text', 'audio', 'visual', 'speaker', 'label'])}
            assert counts['label'] == counts['speaker'] == counts['visual'] == len(x)
            rows.append(dict(file_a=a, file_b=b, split=part, n=len(x), **counts))
        del left, right, x, y
    save('feature_matches.csv', rows)


@torch.inference_mode()
def check(ds):
    cfg, data = data_for(ds)
    models, _, metrics = load_models(ds, cfg, False)
    records, ensemble = [], []
    for part in ('train', 'val'):
        orig = data[part]
        gt = torch.cat([v[-1] for v in orig.values()])
        full = soft(models, orig, False)
        if part == 'val':
            for p, r in zip(full, metrics):
                np.testing.assert_allclose(views.wf(gt, p.argmax(1)), r['val'][r['epoch']-1]['wf1'],
                                           atol=1e-6)
        for axis in (0, 1):
            masked = {k: tuple(torch.zeros_like(x) if idx == axis else x
                               for idx,x in enumerate(values)) for k,values in orig.items()}
            prob = soft(models, masked, False)
            if axis == 1:
                ensemble.extend(evaluate(ds, part, gt, full, prob))
            for s, r, p, t in zip(run.SEEDS, metrics, full, prob):
                a, b = p.argmax(1), t.argmax(1)
                records.append(dict(dataset=ds,split=part,seed=s,epoch=r['epoch'], remove='ta'[axis],
                                    n=len(gt),full_wf1=views.wf(gt, a),without_wf1=views.wf(gt,b),
                                    flip_pct=float(100*(a!=b).double().mean()),
                                    full_gt_prob=float(p[torch.arange(len(gt)),gt].mean()),
                                    fixed=int(((a!=gt)&(b==gt)).sum()), lost=int(((a==gt)&(b!=gt)).sum())))
    save(ds+'_reliance.csv',records)
    save(ds+'_second_pass.csv',ensemble)


if __name__ == '__main__':
    torch.set_num_threads(1)
    if sys.argv[1] == 'compare':
        compare()
    else:
        assert sys.argv[1] in ('f1','f2','f3','f4')
        check(sys.argv[1])
