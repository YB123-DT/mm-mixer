"""Compare independently trained TV teachers with TAV on M3ED, including error overlap."""
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.o2_m3ed import run
from intervene import save, views

ROOT = Path('/data2/yb/datasets/M3ED/official')
AUDIO = Path('../O2_M3ED_Audio_20261214')
ORIGINAL = Path('../O2_M3ED_20261213')


def load_models(ds, cfg, tv):
    result, hashes, refs = [], [], []
    for s in run.SEEDS:
        d = AUDIO/f'TV{ds[-1]}_{s}' if tv else ORIGINAL/ds/f'ce_{s}'
        if tv:
            c = views.read(d/'config.json')
            assert all(c[k] == cfg[k] for k in ('lr','batch_size','epochs','wd','dropout','pickle','sha256','selection'))
            assert c['modalities'] == 'TV' and c['seed'] == s
        record = views.read(d/'metrics.json')
        assert record['seed'] == s and record['selection'] == 'val_wf1'
        assert record['epoch'] == 1+np.argmax([r['wf1'] for r in record['val']])
        path = d/'best.pt'
        net = run.O2('m3ed_is10' if ds == 'f1' else 'm3ed')
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        result.append(net.eval())
        hashes.append(views.digest(path))
        refs.append(record)
    return result, hashes, refs


def soft(models, rows, tv, device='cpu'):
    if tv:
        rows = {k:(t, torch.zeros_like(a), v, sp, y) for k,(t,a,v,sp,y) in rows.items()}
    block = run.cache(models, rows, device)
    assert list(rows) == list(block)
    return torch.cat(list(block.values()), 1)


def evaluate(ds, split, y, p, t):
    pred = p.argmax(-1)
    ce = p.mean(0).argmax(-1)
    blind = (pred != y).all(0)
    unanimous = (pred == y).all(0)
    out = []
    for name, trial in [('tav', p), ('tv', t), ('half', (p+t)/2)]:
        q = trial.mean(0)
        vote = q.argmax(1)
        ok = vote == y
        out.append(dict(dataset=ds, split=split, ensemble=name, n=len(y), ce_blind=int(blind.sum()),
                        rescued=int((blind & ok).sum()), ce_all_right=int(unanimous.sum()),
                        lost_unanimous=int((unanimous & ~ok).sum()),
                        fixed=int(((ce != y) & ok).sum()), lost=int(((ce == y) & ~ok).sum()),
                        wf1=views.wf(y, vote), acc=float(ok.double().mean()*100),
                        nll=float(-q[torch.arange(len(y)), y].double().clamp_min(1e-30).log().mean())))
    return out


@torch.inference_mode()
def audit(ds):
    cfg = views.read(ORIGINAL/ds/'config.json')
    data = run.load(ROOT, ROOT/cfg['pickle'])
    original, _, ref = load_models(ds, cfg, False)
    alt, _, tvref = load_models(ds, cfg, True)
    report = []
    for split in ('val', 'test'):
        rows = data[split]
        y = torch.cat([r[-1] for r in rows.values()])
        if split == 'test':
            scores, labels = torch.load(ds+'.private', weights_only=True)
            assert torch.equal(y, labels)
            p = scores[:3]
        else:
            p = soft(original, rows, False)
        t = soft(alt, rows, True)
        for output, records in ((p, ref), (t, tvref)):
            for probs, r in zip(output, records):
                score = r['val'][r['epoch']-1] if split == 'val' else r['test']
                np.testing.assert_allclose(views.wf(y, probs.argmax(1)), score['wf1'], atol=1e-6)
        report.extend(evaluate(ds, split, y, p, t))
        torch.save((p, t, y), f'{ds}_{split}.private')
    save(ds+'_specialist.csv', report)


if __name__ == '__main__':
    torch.set_num_threads(1)
    audit(sys.argv[1])
