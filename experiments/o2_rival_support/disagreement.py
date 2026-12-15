"""Compare three CE and three vote-trained teachers on train and development only."""
from pathlib import Path
import csv
import os
import torch
from torch.nn.functional import one_hot
from sklearn.metrics import f1_score
from panel_cache import FULL, M3, SEEDS, m3, tr, data, digest, read
from heldout import config, heldout


@torch.no_grad()
def development_iem(b):
    q, session = heldout(b)
    probs = torch.full_like(q, torch.nan)
    spans = dict(zip(b['keys'], torch.arange(len(b['y'])).split(b['lengths'])))
    for f in range(1, 5):
        keys = config(f, 0)['dev_dialogue_ids']
        ids = torch.cat([spans[k] for k in keys])
        assert (session[ids] == f).all()
        for j, s in enumerate(SEEDS):
            src = Path(f'directfit/cv{f}_direct_{s}')
            cfg = read(src/'config.json')
            stamp = read(src/'verified.json')
            assert stamp['checkpoint'] == digest(src/'best_dev.pt')
            assert keys == cfg['dev_dialogue_ids'] and not set(keys).intersection(cfg['train_dialogue_ids'])
            model = tr.build_model(tr.MixerConfig(**cfg['model']))
            ckpt = torch.load(src/'best_dev.pt', map_location='cpu', weights_only=False)
            model.load_state_dict(ckpt['model'], strict=True)
            model.eval().cuda()
            rows, labels, block = [], [], []
            for batch in data(cfg, 'dev'):
                x = tr.move_batch(batch, 'cuda')
                mask = x['umask'].bool()
                rows.extend(batch['dialogue_ids'])
                labels.append(x['labels'][mask].cpu())
                block.append(model(x)['logits'][mask].softmax(-1).cpu())
            assert rows == keys and torch.equal(torch.cat(labels), b['y'][ids])
            pred = torch.cat(block)
            assert pred.argmax(1).tolist() == read(src/'best_dev_predictions.json')['predictions']
            probs[ids, j] = pred
    return q, probs, b['y'], session


@torch.no_grad()
def development_m3(b):
    cfg = read(FULL/'f4_human_0/config.json')
    rows = m3.load(M3, M3/cfg['pickle'])['val']
    assert not set(rows).intersection(b['keys'])
    y = torch.cat([r[-1] for r in rows.values()])
    sets = []
    for family in ('ce','vote'):
        models = []
        for s in SEEDS:
            folder = (Path(f'../O2_M3ED_20261213/f4/ce_{s}') if family == 'ce'
                      else FULL/f'f4_human_{s}')
            model = m3.O2('m3ed')
            model.load_state_dict(torch.load(folder/'best.pt', map_location='cpu', weights_only=True))
            model.eval().cuda()
            record = read(folder/'metrics.json')
            assert record['selection'] == 'val_wf1' and record['seed'] == s
            assert m3.score(model, rows, 'cuda') == record['val'][record['epoch']-1]
            models.append(model)
        bank = m3.cache(models, rows, 'cuda')
        assert list(bank) == list(rows)
        sets.append(torch.cat(list(bank.values()), 1).transpose(0, 1))
    return sets[0], sets[1], y, torch.ones(len(y), dtype=torch.long)


def compare(q, p, y, mask):
    assert q.shape == p.shape and q.shape[:2] == (len(y), 3)
    for v in (q,p):
        assert torch.isfinite(v).all()
        torch.testing.assert_close(v.sum(-1), torch.ones_like(v[...,0]))
    a, b, labels = q[mask].mean(1), p[mask].mean(1), y[mask]
    pa, pb = a.argmax(1), b.argmax(1)
    disagree = pa != pb
    n = int(disagree.sum())
    x, z = (pa == labels) & disagree, (pb == labels) & disagree
    mix = (.5 * (a + b)).argmax(1)
    outcomes = [int(x.sum()), int(z.sum()), int((disagree & ~x & ~z).sum())]
    assert sum(outcomes) == n
    def pct(t):
        return round(float(t.double().mean())*100, 4)
    def wf1(yhat):
        return round(100*f1_score(labels, yhat, average='weighted'), 4)
    return [len(labels), n, *outcomes, pct(x[disagree]), pct(z[disagree]),
            pct((mix==labels)[disagree]), wf1(pa), wf1(pb), wf1(mix)]


def main(writer):
    writer.writerow(('dataset split group n disagreements ce_only vote_only neither '
                     'ce_pct vote_pct mixed_pct ce_wf1 vote_wf1 mixed_wf1').split())
    for ds in ('iemocap','f4'):
        b = torch.load(ds+'.bundle', weights_only=False)
        bank = torch.load(ds+'.direct', weights_only=True)
        assert b['keys']==bank['keys'] and torch.equal(b['y'],bank['y'])
        q, p, y = b['p'], bank['probs'], b['y']
        ones = torch.ones_like(b['valid'])
        gt = one_hot(y, q.shape[-1]).bool()
        alt = b['h'].masked_fill(gt, 0).sum(1)>0
        for name, mask in [('all', ones), ('mapped', b['valid']),
                           ('no_rival', b['valid'] & ~alt), ('with_rival', b['valid'] & alt)]:
            row = [ds,'train',name,*compare(q,p,y,mask)]
            writer.writerow(row)
            print(*row, flush=True)
        q,p,y,fold = development_iem(b) if ds=='iemocap' else development_m3(b)
        rows = [('all', torch.ones_like(y,dtype=torch.bool))]
        if ds=='iemocap':
            rows += [('mapped', b['valid'])] + [(f'session{f}', fold == f) for f in range(1,5)]
        for name, mask in rows:
            row = [ds, 'dev', name, *compare(q,p,y,mask)]
            writer.writerow(row)
            print(*row, flush=True)


if __name__ == '__main__':
    print('device', os.environ['CUDA_VISIBLE_DEVICES'], flush=True)
    with open('disagreement.csv','w') as dest:
        main(csv.writer(dest,lineterminator='\n'))
