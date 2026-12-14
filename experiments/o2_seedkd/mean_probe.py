"""Exploratory grouped log-score comparisons. No student updates."""
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, xlogy
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score


def features(p):
    np.testing.assert_allclose(p.sum(-1), 1, atol=1e-10)
    full = p[:, 0]
    mu = full.mean(0)
    entropy = lambda x: -xlogy(x, x).sum(-1)
    js = entropy(mu) - entropy(full).mean(0)
    np.testing.assert_allclose(js, (full*np.log(full/mu)).sum(-1).mean(0), atol=1e-12)
    logp = np.log(mu)
    base = [logp, mu, mu**2, mu*entropy(mu)[:, None]]
    disagreement = [full.std(0), mu*js[:, None]]
    delta = full[:, None] - p[:, 1:]
    means, deviations = list(delta.mean(0)), list(delta.std(0))
    sets = dict(B=base, D=base+disagreement, M=base+means,
                DM=base+disagreement+means, DMV=base+disagreement+means+deviations)
    return {k: np.stack(v, -1) for k, v in sets.items()}, js.mean()


def predict(x, y, groups, penalty):
    # One shared coefficient per feature across emotion classes, plus class intercepts.
    n, c, d = x.shape
    pred = np.full((n,c), np.nan)
    for tr, te in GroupKFold(5).split(x, y, groups):
        assert not set(groups[tr]).intersection(groups[te])
        z = x-x.mean(1, keepdims=True)
        z = z / z[tr].std((0,1)).clip(1e-6)
        a = z[tr]
        labels = np.eye(c)[y[tr]]
        def objective(w):
            lp = log_softmax(a @ w[:d]+w[d:], axis=1)
            err = np.exp(lp)-labels
            grad = np.r_[np.einsum('nc,ncd->d',err,a), err.sum(0)]
            return -(labels*lp).sum()+penalty*(w@w)/2, grad+penalty*w
        fit = minimize(objective, np.zeros(d+c), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=500,ftol=1e-11))
        assert fit.success, fit.message
        pred[te] = log_softmax(z[te] @ fit.x[:d]+fit.x[d:], axis=1)
    assert np.isfinite(pred).all()
    return -pred[np.arange(n),y], 100*f1_score(y, pred.argmax(1), average='weighted')


def main():
    rows = []
    for ds in ('iemocap','meld','f1','f4'):
        for pct in (10,20,40,60,100):
            data = np.load(f'{ds}_{pct}.npz')
            y, g = data['y'], data['group']
            x, js = features(data['p'])
            counts = np.bincount(g)
            draws = np.random.default_rng(2025).multinomial(len(counts),
                        np.ones(len(counts))/len(counts), size=2000)
            for penalty in (1.,10.):
                scores = {k:predict(v,y,g,penalty) for k,v in x.items()}
                for b,t in [('B','D'),('B','M'),('M','DM'),('DM','DMV'),('B','DMV')]:
                    diff = scores[b][0]-scores[t][0]
                    boot = (draws@np.bincount(g,weights=diff))/(draws@counts)
                    lo,hi = np.quantile(boot,[.025,.975])
                    rows.append(dict(dataset=ds,pct=pct,n=len(y),dialogs=len(counts),
                                penalty=penalty,js=js,base=b,extra=t,
                                nll_base=scores[b][0].mean(),gain=diff.mean(),lo=lo,hi=hi,
                                wf1_base=scores[b][1],wf1_delta=scores[t][1]-scores[b][1]))
    with Path('probe.csv').open('x') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
