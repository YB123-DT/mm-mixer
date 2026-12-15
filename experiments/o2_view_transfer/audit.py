"""Replay students and compute paired whole-dialogue contrasts, without exporting utterances."""
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import f1_score
import torch

from intervene import save, views
from specialist import ROOT, run
from transfer import baseline, sha

SRC = Path('../O2_ViewTransfer_20261215')
COUNT = Path('../O2_ViewCount_20261215')
CSS = Path('../O2_CSSViews_20261215')
REUSE = Path('../O2_ViewReuse_20261215')
ARCHIVE = Path('../O2_KDHigh_20261213')
CROSS = Path('../O2_ViewReuseCross_20261215')
FACTOR = Path('../O2_ViewFactor_20261215')
VOTES = dict(human='SupportFull', votemass='VoteMass',
             entropyvote='VoteMimic', constantvote='VoteConstant')


def folder(ds, mode, s):
    if mode == 'mean':
        if ds.startswith('f'):
            return baseline(ds, s)
        return ARCHIVE/ds/f'T1_A1/runs/{ds}_O2_seed{s}'
    if mode in VOTES:
        parent = Path(f'../O2_{VOTES[mode]}_20261215')
    elif mode in ('mass', 'rivals'):
        parent = FACTOR
    elif mode == 'reuse':
        parent = REUSE if ds == 'f4' else CROSS
    elif mode in ('six', 'tvonly'):
        parent = COUNT
    else:
        parent = SRC if ds.startswith('f') else CSS
    job = parent/f'{ds}_{mode}_{s}'
    assert (job/'verified').exists(), job
    return job if ds.startswith('f') else job/f'runs/{ds}_O2_seed{s}'


def verify_features(ds, mode, seed, d):
    cfg = views.read(d/'config.json')
    ref = views.read(folder(ds,'mean',seed)/'config.json')
    if ds.startswith('f'):
        for key in ('pickle','sha256','lr','epochs','wd','dropout','batch_size','seed','labels',
                    'kd_weight','temperature','target_sha256','selection'):
            assert cfg[key] == ref[key], key
        if mode in ('mix', 'mask', 'six', 'tvonly', 'reuse', 'mass', 'rivals'):
            path = SRC/f'{ds}_{mode}.pt' if mode in ('mix', 'mask') else COUNT/(mode+'.pt')
            if mode == 'reuse':
                path = (REUSE if ds == 'f4' else CROSS)/'reuse.pt'
            if mode in ('mass', 'rivals'):
                path = FACTOR/f'{ds}_{mode}'/f'{ds}.pt'
                assert views.read(path.with_suffix('.json')) == cfg['transfer']
                assert cfg['transfer']['source_cache'] == views.digest(SRC/f'{ds}_mix.pt')
            assert views.digest(path) == cfg['transfer']['cache']
            actual = torch.load(path, weights_only=True)
            assert sha(torch.cat(list(actual.values()),1)) == cfg['transfer']['target']
            assert cfg['exposure'] == [0]*50
            if mode == 'mask':
                reference = torch.load(SRC/(ds+'.pt'), weights_only=True)
                assert list(reference) == list(actual)
                for k in reference:
                    torch.testing.assert_close(reference[k].mean(0), actual[k][0], atol=0, rtol=0)
    else:
        for key in ('model','parameter_count','train_dialogue_ids','test_dialogue_ids','pickle_sha256','classes'):
            assert cfg[key] == ref[key], key
        for key in ('seed','lr','weight_decay','epochs','batch_size','kd_alpha','causal','modality_dropout'):
            assert cfg['training'][key] == ref['training'][key], key
        if mode != 'mean':
            meta = cfg['training']['kd_meta']
            assert meta['source_cache'] == ref['training']['kd_meta']['cache']
            assert meta == views.read(d.parents[1]/(ds+'.json'))
            assert views.digest(d.parents[1]/(ds+'.pt')) == meta['cache']
            if mode in ('mass', 'rivals'):
                assert meta['mix_cache'] == views.digest(CSS/f'{ds}_mix'/f'{ds}.pt')
            if mode.startswith('mask'):
                old = torch.load(ARCHIVE/ds/'T1_A1'/(ds+'.pt'), weights_only=False)
                new = torch.load(d.parents[1]/(ds+'.pt'), weights_only=False)
                assert list(old) == list(new) and all(torch.equal(old[k][0],new[k][0]) for k in old)
    if mode.startswith('mask'):
        counts = views.read((d if ds.startswith('f') else d.parents[1])/'mask.json')
        assert .29 < counts['removed']/counts['eligible'] < .31
        return counts
    return dict(eligible=0,removed=0)


@torch.inference_mode()
def m3_predictions(ds, d, data, rule, remove=''):
    metrics, report = [views.read(d/name) for name in ('metrics.json','verified.json')]
    assert len(report['test_curve']) == len(metrics['val']) == 50
    assert report['epoch'] == 1 + np.argmax(report['test_curve'])
    assert report['val_epoch'] == metrics['epoch'] == 1 + np.argmax([r['wf1'] for r in metrics['val']])
    peak = rule == 'peak'
    ref = report if peak else metrics['test']
    epoch = report['epoch'] if peak else report['val_epoch']
    assert ref['wf1'] == report['test_curve'][epoch-1]
    model = run.O2('m3ed' if ds == 'f4' else 'm3ed_is10')
    path = d/('test_peak.pt' if peak else 'best.pt')
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    model.eval()
    parts = []
    for _, b in run.batches(data,'cpu'):
        if remove:
            b[remove] = torch.zeros_like(b[remove])
        parts.append(model(b)[b['umask']].softmax(-1).argmax(-1).cpu().numpy())
    return np.concatenate(parts), ref, epoch


def css_predictions(d, y):
    metrics = views.read(d/'best_test_metrics.json')
    hist = views.read(d/'history.json')
    r = views.read(d/'best_test_predictions.json')
    assert len(hist) == views.read(d/'config.json')['training']['epochs']
    assert metrics['epoch'] == 1 + np.argmax([e['weighted_f1'] for e in hist])
    assert metrics['weighted_f1'] == r['weighted_f1']
    np.testing.assert_array_equal(r['labels'],y)
    return np.array(r['predictions']), dict(wf1=100*r['weighted_f1'], acc=100*r['accuracy'],
                                            class_f1=np.array(r['class_f1'])*100), metrics['epoch']


def bootstrap(y, pred, lengths, c, weights):
    # The same test-dialogue multiplicities are used for every mode and seed.
    starts = np.cumsum([0]+lengths[:-1])
    cm = np.add.reduceat(np.eye(c*c)[c*y[:, None]+pred.T], starts, axis=0)
    res = (weights@cm.reshape(len(lengths),-1)).reshape(-1,3,c,c)
    support = res.sum(-1)
    f = 2*res.diagonal(axis1=-2,axis2=-1)/np.maximum(support+res.sum(-2),1)
    return 100*((f*support).sum(-1)/support.sum(-1)).mean(-1)


def test_data(ds):
    if ds.startswith('f'):
        cfg = views.read(baseline(ds)/'config.json')
        data = run.load(ROOT, ROOT/cfg['pickle'])['test']
        labels = [r[-1].numpy() for r in data.values()]
        ps, gt = torch.load(SRC/(ds+'.private'), weights_only=True)
        np.testing.assert_array_equal(np.concatenate(labels),gt.numpy())
        yhat = ps[:3].argmax(-1).numpy()
        names = run.LABELS
    else:
        home = ARCHIVE/ds
        sys.path[:0] = [str(home/'code'), str(home)]
        import kd
        cfg = views.read(home/'base'/f'{ds}_O2_seed0/config.json')
        labels = [y[m].numpy() for b in kd.loader(cfg,'test') for y,m in zip(b['labels'],b['umask'])]
        assert len(labels) == len(cfg['test_dialogue_ids'])
        refs = [views.read(home/'base'/f'{ds}_O2_seed{s}/best_test_predictions.json') for s in run.SEEDS]
        assert all(np.array_equal(r['labels'], np.concatenate(labels)) for r in refs)
        yhat = np.array([r['predictions'] for r in refs])
        names = cfg['classes']
        data = None
    return np.concatenate(labels), list(map(len, labels)), names, data, yhat


def run_audit(ds, modes, tag):
    y, lengths, names, data, teacher = test_data(ds)
    c = len(names)
    blind = (teacher != y).all(0)
    assert int(blind.sum()) == views.read(Path('../O2_KDViews_20261214')/(ds+'.json'))['teacher']['all_wrong']
    n = len(lengths)
    weights = np.random.default_rng(20261214).multinomial(n,np.full(n,1/n),size=3000)
    rows, classes, pairs, errors = [], [], [], []
    for rule in (('val','peak') if ds.startswith('f') else ('peak',)):
        results, random_scores, predictions = {}, {}, {}
        for mode in ['mean', *modes]:
            preds, values, per_class = [], [], []
            for seed in run.SEEDS:
                d = folder(ds, mode, seed)
                counts = verify_features(ds, mode, seed, d)
                if data is not None:
                    pred, ref, epoch = m3_predictions(ds, d, data, rule)
                else:
                    pred, ref, epoch = css_predictions(d, y)
                f = 100*f1_score(y,pred,labels=range(c),average=None,zero_division=0)
                wf = np.average(f, weights=np.bincount(y,minlength=c))
                np.testing.assert_allclose(f,ref['class_f1'],atol=1e-6)
                np.testing.assert_allclose([wf,100*(y==pred).mean()],[ref['wf1'],ref['acc']],atol=1e-6)
                preds.append(pred)
                values.append(wf)
                per_class.append(f)
                rows.append(dict(dataset=ds,selection=rule,mode=mode,seed=seed,epoch=epoch,
                                 wf1=wf,acc=ref['acc'],macro_f1=f.mean(),**counts))
            pred = np.stack(preds)
            predictions[mode] = pred
            results[mode] = np.array(values)
            random_scores[mode] = bootstrap(y,pred,lengths,c,weights)
            f = np.mean(per_class,0)
            if mode == 'mean':
                old = f
            for k, label in enumerate(names):
                count = int((y == k).sum())
                classes.append(dict(dataset=ds,selection=rule,mode=mode,label=label,n=count,
                                    f1=f[k],delta=f[k]-old[k],wf1_contribution=count*(f[k]-old[k])/len(y)))
            correct = pred == y
            base_ok = predictions['mean'] == y
            errors.append(dict(dataset=ds, selection=rule,mode=mode,teacher_all_wrong=int(blind.sum()),
                               rescued_total=int(correct[:,blind].sum()),kd_all_wrong=int((~correct.any(0)).sum()),
                               fixed_total=int((correct & ~base_ok).sum()),lost_total=int((~correct & base_ok).sum())))
            print(ds,rule,mode,round(np.mean(values),3),round(np.std(values,ddof=1),3),flush=True)
        contrasts = [(m,'mean') for m in modes]
        contrasts.extend((l,r) for l,r in [('mix','mask'),('mix','six'),('mix','tvonly'),('mix','reuse'),
                         ('mix','mass'), ('mix','rivals'), ('mass','rivals'),
                         ('entropyvote','constantvote'),('human','votemass'),('mix','human')]
                         if l in modes and r in modes)
        if {'mix','mass','rivals'}.issubset(modes):
            for scores in (results, random_scores):
                scores['mix+mean'] = scores['mix'] + scores['mean']
                scores['mass+rivals'] = scores['mass'] + scores['rivals']
            contrasts.append(('mix+mean', 'mass+rivals'))
        for m,r in contrasts:
            lo,hi = np.percentile(random_scores[m]-random_scores[r],[2.5,97.5])
            delta = results[m]-results[r]
            pairs.append(dict(dataset=ds, selection=rule, a=m,b=r,dialogues=n,seed0=delta[0],
                              seed1=delta[1],seed42=delta[2],mean=delta.mean(),low=lo,high=hi))
    for suffix,table in [('seeds',rows), ('classes',classes), ('paired',pairs), ('errors',errors)]:
        save(f'{ds}_{tag}_{suffix}.csv',table)


if __name__ == '__main__':
    torch.set_num_threads(1)
    run_audit(sys.argv[1], sys.argv[3:], sys.argv[2])
