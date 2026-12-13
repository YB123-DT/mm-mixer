"""Frozen-feature history probe. Execute on biggpu in O2_shift_20261213."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.covariance import LedoitWolf
from sklearn.metrics import average_precision_score, roc_auc_score
import sklearn

from history_run import CSSDialogueDataset, read, verify_source

K = 32
OUT = Path('residual')
SEEDS = (0, 1, 42)


def load(cfg, split):
    ds = cfg['model']['dataset']
    data = CSSDialogueDataset(cfg['training']['pickle'], ds, split)
    assert data.dialogue_ids == cfg[split + '_dialogue_ids']
    x = {m: np.concatenate([r[m].numpy() for r in data]) for m in 'tav'}
    y = np.concatenate([r['labels'].numpy() for r in data])
    spk = [r['qmask'].argmax(1).numpy() for r in data]
    return x, y, spk


def previous(speakers, valid):
    indexes = np.full((len(valid), 2), -1, dtype=int)
    i = 0
    for dialogue in speakers:
        last = {}
        for s in dialogue:
            indexes[i] = last.get(s, -1), max((j for k,j in last.items() if k != s), default=-1)
            if valid[i]:
                last[s] = i
            i += 1
    assert i == len(valid) and (indexes < np.arange(i)[:,None]).all()
    return indexes


def history(z, speakers, valid):
    idx = previous(speakers, valid)
    past = np.where((idx >= 0)[:,:,None], z[idx.clip(min=0)], 0)
    return np.column_stack((past.reshape(len(z), -1), idx >= 0))


def features(train, test):
    # Each modality is projected and forecast independently. Zero vectors never enter fitting.
    outputs = []
    diagnostics = {}
    for m in 'tav':
        x, u = train[0][m], test[0][m]
        a, b = (np.linalg.norm(v, axis=1) > 1e-6 for v in (x,u))
        pca = PCA(K, whiten=True, svd_solver='randomized', random_state=0).fit(x[a])
        z, t = (pca.transform(v).astype(float) for v in (x,u))
        design, future = history(z, train[2], a), history(t, test[2], b)
        model = Ridge(alpha=1.).fit(design[a], z[a])
        residual = z - model.predict(design)
        error = t - model.predict(future)
        diagnostics[m] = dict(train=int(a.sum()), test=int(b.sum()),
                              retained=float(pca.explained_variance_ratio_.sum()),
                              skill=float(1 - np.square(error[b]).sum()/np.square(t[b]).sum()))
        outputs.append((a,b,residual,error,t))
    return outputs, diagnostics


def energies(outputs):
    # Fit joint covariance on complete training rows for each observed subset.
    # Use the SAME diagonal blocks for the independent control.
    n = len(outputs[0][1])
    result = {k:np.full(n, np.nan) for k in ('current','independent','joint','t','a','v')}
    for m,(a,b,r,e,t) in zip('tav', outputs):
        result[m][b] = LedoitWolf().fit(r[a]).mahalanobis(e[b])/K
    patterns = np.column_stack([item[1] for item in outputs])
    for mask in np.unique(patterns, axis=0):
        assert mask.any()
        rows = (patterns == mask).all(1)
        group = [v for v, valid in zip(outputs, mask) if valid]
        fit = np.logical_and.reduce([v[0] for v in group])
        r = np.column_stack([v[2][fit] for v in group])
        e = np.column_stack([v[3][rows] for v in group])
        cov = LedoitWolf().fit(r)
        result['joint'][rows] = cov.mahalanobis(e)/r.shape[1]
        centered = e - cov.location_
        scores = []
        for j in range(len(group)):
            sl = slice(j*K, (j+1)*K)
            v = centered[:,sl]
            scores.append((v * np.linalg.solve(cov.covariance_[sl,sl],v.T).T).mean(1))
        result['independent'][rows] = np.mean(scores,axis=0)
        result['current'][rows] = np.square(np.column_stack([v[4][rows] for v in group])).mean(1)
    assert all(np.isfinite(result[k]).all() for k in ('joint','independent','current'))
    return result


def run(ds):
    cfg = read(Path('base') / f'{ds}_O2_seed0/config.json')
    verify_source(cfg)
    train, test = load(cfg, 'train'), load(cfg, 'test')
    outputs, diag = features(train,test)
    scores = energies(outputs)
    y = test[1]
    prev = previous(test[2], np.ones(len(y), dtype=bool))[:,0]
    rows = []

    def evaluate(seed, group, mask, target, predictors):
        for name, score in predictors.items():
            eligible = mask & np.isfinite(score)
            truth = target[eligible]
            rows.append(dict(dataset=ds, seed=seed, group=group, signal=name, n=int(eligible.sum()),
                             positives=int(truth.sum()), prevalence=truth.mean(),
                             auc=roc_auc_score(truth,score[eligible]),
                             ap=average_precision_score(truth,score[eligible])))

    evaluate('shared','true_shift',prev>=0, y != y[prev],scores)
    for seed in SEEDS:
        key = f'{ds}_O2_seed{seed}'
        ref = read(Path('base') / key / 'best_test_predictions.json')
        assert ref['labels'] == y.tolist()
        with np.load(Path('confidence') / (key+'.npz')) as probs:
            a,b = probs['full'],probs['self']
        full, single = a.argmax(1), b.argmax(1)
        assert full.tolist() == ref['predictions']
        assert single.tolist() == read(Path('masked')/(key+'.json'))['predictions']
        use = (prev>=0) & ((full==y) ^ (single==y))
        delta = b.max(1)-a.max(1)
        for group, mask in [('disagree',use), ('repeat', use & (full==full[prev]))]:
            evaluate(seed,group,mask,single==y,dict(confidence=delta, **scores,
                     confidence_v=np.where(outputs[2][1],delta,np.nan)))
    (OUT/f'{ds}.json').write_text(json.dumps(dict(features=diag, sklearn=sklearn.__version__,
        numpy=np.__version__, source=cfg['source_commit'], pickle_sha256=cfg['pickle_sha256']),indent=2)+'\n')
    with (OUT/f'{ds}.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(ds,diag,flush=True)


if __name__ == '__main__':
    assert previous([[0,1,0,1],[0,0]],np.array([1,0,1,1,1,1])).tolist() == [
        [-1,-1],[-1,0],[0,-1],[-1,2],[-1,-1],[4,-1]]
    for dataset in ('iemocap','meld'):
        run(dataset)
