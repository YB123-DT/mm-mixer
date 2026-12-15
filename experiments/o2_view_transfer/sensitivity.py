"""Count test-time changes after deleting T, A or V, and shared-error correction.

The same validation-picked M3ED snapshots as the original archive are used.
Models are scored separately and no modified prediction enters training.
"""
from pathlib import Path
import sys

import numpy as np
import torch

from audit import SRC, CSS, ARCHIVE, folder, test_data
from intervene import views, save
from specialist import run, evaluate
from css import apply_tv
from transfer import sha


def turn_changes(y, original, changed):
    changed_mask = original != changed
    corrected = changed_mask & (changed == y)
    broken = changed_mask & (original == y)
    return dict(changed=int(changed_mask.sum()),fixed=int(corrected.sum()),lost=int(broken.sum()),
                flip_pct=100*changed_mask.mean(),wf1_drop=views.wf(y,original)-views.wf(y,changed))


def css_teacher(ds, y):
    import kd
    cfg = views.read(ARCHIVE/ds/f'base/{ds}_O2_seed0/config.json')
    batches = list(kd.loader(cfg, 'test'))
    bank = []
    for mode in ('base', 'tv'):
        parts = []
        for s in run.SEEDS:
            d = ARCHIVE/ds/f'base/{ds}_O2_seed{s}' if mode == 'base' else CSS/f'{ds}_tv_{s}/fit'
            net = kd.reload_model(cfg, d/'best_test.pt')
            if mode == 'tv':
                net.register_forward_pre_hook(apply_tv)
            out = torch.cat([net(b)['logits'][b['umask']].softmax(-1) for b in batches])
            pred = views.read(d/'best_test_predictions.json')
            assert pred['labels'] == y.tolist() and pred['predictions'] == out.argmax(1).tolist()
            parts.append(out)
        bank.append(torch.stack(parts))
    return bank


def training_diagnostic(ds):
    """No ballots. Use only the three training-view means, main labels and the CSS split."""
    if ds.startswith('f'):
        ref = views.read(SRC/(ds+'.json'))
        d = torch.load(SRC/(ds+'.pt'),weights_only=True)
        mix = torch.load(SRC/f'{ds}_mix.pt',weights_only=True)
        assert list(d) == list(mix)
        assert sha(torch.cat(list(d.values()),1)) == ref['tav']['probs']
        assert sha(torch.cat(list(mix.values()),1)) == ref['mix']['target']
        q = torch.cat(list(d.values()),1).mean(0)
        half = torch.cat(list(mix.values()),1)[0]
        tv = (2*half-q).clamp_min(0)
        tv /= tv.sum(-1,keepdim=True)
        cfg = views.read(Path(f'../O2_M3ED_20261213/{ds}/config.json'))
        root = Path('/data2/yb/datasets/M3ED/official')
        rows = run.load(root,root/cfg['pickle'])['train']
        assert list(d) == list(rows)
        gt = torch.cat([row[-1] for row in rows.values()])
        assert sha(gt) == ref['labels']
        names = run.LABELS
    else:
        old = ARCHIVE/ds/'T1_A1'
        d = torch.load(old/(ds+'.pt'),weights_only=False)
        q, gt = [torch.cat(items) for items in zip(*d.values())]
        cfg = views.read(ARCHIVE/ds/f'base/{ds}_O2_seed0/config.json')
        assert list(d) == cfg['train_dialogue_ids']
        names = cfg['classes']

        def read_kd(mode):
            t = torch.load(CSS/f'{ds}_{mode}/{ds}.pt',weights_only=False)
            assert list(d) == list(t) and all(torch.equal(d[k][1],v[1]) for k,v in t.items())
            return torch.cat([v[0] for v in t.values()])

        half = read_kd('mix')
        tvbank = torch.load(CSS/f'{ds}_tv.pt',weights_only=False)
        assert list(tvbank) == list(d)
        tv = torch.cat([v[0] for v in tvbank.values()])
        torch.testing.assert_close(half,.5*(q+tv))
    out = []
    base = q.argmax(-1)
    neu = [k.lower() for k in names].index('neutral')
    for mode, p in [('mean',q),('tv',tv),('mix',half)] + ([('laonly', read_kd('laonly'))] if not ds.startswith('f') else []):
        pred = p.argmax(1)
        for k, label in enumerate([*names,'all']):
            keep = gt == k if k<len(names) else gt>=0
            ok, previous = pred == gt, base == gt
            n = int(keep.sum())
            out.append(dict(dataset=ds,mode=mode,label=label,n=n,correct=int((keep & ok).sum()),
                            neutral=int((keep & (pred == neu)).sum()),true_prob=float(p[keep,gt[keep]].double().mean()),
                            changed=int((keep & (pred != base)).sum()),fixed=int((keep & ok & ~previous).sum()),
                            lost=int((keep & ~ok & previous).sum())))
    save(ds+'_training.csv',out)


@torch.inference_mode()
def run_checks(ds, modes):
    y, _, _, data, _ = test_data(ds)
    if data is None:
        p,t = css_teacher(ds,y)
        save(ds+'_specialist.csv',evaluate(ds,'test',torch.from_numpy(y),p,t))
        import kd
        cfg = views.read(ARCHIVE/ds/f'base/{ds}_O2_seed0/config.json')
        batches = list(kd.loader(cfg, 'test'))
    else:
        p,t,gt = torch.load(SRC/f'{ds}_test.private',weights_only=True)
        np.testing.assert_array_equal(gt.numpy(),y)
        batches = [b for _,b in run.batches(data,'cpu')]
    yhat = p.mean(0).argmax(-1).numpy()
    tv = t.mean(0).argmax(-1).numpy()
    half = ((p+t)/2).mean(0).argmax(-1).numpy()
    blind = (p.argmax(-1).numpy() != y).all(0)
    rescued = blind & (tv == y)
    fixed = (yhat != y) & (half == y)
    lost = (yhat == y) & (half != y)
    rows, transfer = [], []
    for mode in ['mean', *modes]:
        for seed in run.SEEDS:
            d = folder(ds,mode,seed)
            if data is None:
                net = kd.reload_model(cfg,d/'best_test.pt')
                ref = 100*views.read(d/'best_test_metrics.json')['weighted_f1']
            else:
                net = run.O2('m3ed' if ds=='f4' else 'm3ed_is10')
                net.load_state_dict(torch.load(d/'best.pt',map_location='cpu',weights_only=True))
                net.eval()
                ref = views.read(d/'verified.json')['val_selected']
            for remove in ('','t','a','v'):
                preds = []
                for b in batches:
                    x = dict(b)
                    if remove:
                        x[remove] = torch.zeros_like(x[remove])
                        x.pop('physical_available',None)
                    z = net(x)
                    if data is None:
                        z = z['logits']
                    preds.append(z[b['umask']].softmax(-1).argmax(1))
                pred = torch.cat(preds).numpy()
                key = dict(dataset=ds,mode=mode,seed=seed)
                if not remove:
                    full = pred
                    np.testing.assert_allclose(views.wf(y,full), ref, atol=1e-6)
                    transfer.append(dict(**key,original_blind=int(blind.sum()),got_blind=int((blind & (full == y)).sum()),
                                         tv_rescues=int(rescued.sum()),got_tv=int((rescued & (full == y)).sum()),
                                         mixed_fixes=int(fixed.sum()),got_fixed=int((fixed & (full == y)).sum()),
                                         mixed_losses=int(lost.sum()),retained=int((lost & (full == y)).sum())))
                    continue
                rows.append(dict(**key,remove=remove,n=len(y),**turn_changes(y,full,pred)))
    save(ds+'_sensitivity.csv',rows)
    save(ds+'_recovery.csv',transfer)


if __name__ == '__main__':
    torch.set_num_threads(1)
    ds = sys.argv[1]
    training_diagnostic(ds)
    run_checks(ds,sys.argv[2:])
