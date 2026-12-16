"""Fit global teacher weights on the archived audit samples. No student training."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize

views = ['tav', 'tv', 'ta', 'av']


def solve(x, metric):
    k = x.shape[1]
    def objective(w):
        p = x @ w
        if metric == 'nll':
            p = np.maximum(p, 1e-30)
            return -np.log(p).mean(), -(x / p[:, None]).mean(0)
        return np.mean((1-p)**2), 2 * x.T @ (p-1) / len(p)

    res = minimize(objective, np.ones(k)/k, jac=True, method='SLSQP',
                   bounds=[(0, 1)]*k, constraints={'type':'eq','fun':lambda w:w.sum()-1},
                   options={'ftol':1e-14, 'maxiter':500})
    assert res.success, res.message
    w = res.x / res.x.sum()
    loss, grad = objective(w)
    gap = w @ grad - grad.min()
    assert gap < 1e-6, gap
    return w, loss, gap


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    audit = json.loads(Path(sys.argv[2]).read_text())
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['dataset','metric',*views,'loss','two_view_tv','two_view_loss','gap'])
    for ds, ref in audit['results'].items():
        f = np.load(folder / (ds+'.npz'))
        y = f['y']
        assert len(y) == ref['n'] == f['lengths'].sum()
        assert all(str(f[v+'_hash']) == ref['hashes'][v] for v in views)
        p = np.stack([f[v] for v in views], 1).astype(float)
        assert (p>=0).all() and np.allclose(p.sum(2),1)
        p /= p.sum(2,keepdims=True)
        x = p[np.arange(len(y)),:,y]
        for metric in ['nll','brier']:
            base = -np.log(x.clip(1e-30)) if metric=='nll' else (1-x)**2
            np.testing.assert_allclose(base.mean(0), [ref[metric]['means'][audit['views'].index(v)] for v in views])
            w, loss, gap = solve(x, metric)
            pair, pair_loss, _ = solve(x[:,:2], metric)
            assert loss <= pair_loss+1e-8
            writer.writerow([ds,metric,*w,loss,pair[1],pair_loss,gap])
