"""Summarize frozen edge cuts by source-to-target lag, using matched target turns too."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def summarize():
    runs = json.loads(Path('lag_audit.json').read_text())['runs']
    assert len(runs)==6
    for run in runs:
        ds, seed = run['dataset'],run['seed']
        path = Path(f'{ds}_{seed}.npz')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==run['output']
        raw = np.load(path)
        for edge in (1,2,3,5,6,7):
            rows = raw['rows']
            ix,k,same,y,p,q,margin,delta = rows[rows[:,0]==edge,1:].T
            assert np.array_equal(raw['y'][ix.astype(int)],y)
            assert np.array_equal(raw['p'][ix.astype(int)],p)
            assert len(np.unique(ix.astype(np.int64)*10000+k.astype(np.int64)))==len(ix)
            common = np.bincount(ix[k<=3].astype(int),minlength=run['n'])==4
            for group,sel in [('all',k>=0),('same',same==1),('other',same==0),
                              ('matched',common[ix.astype(int)] & (k<=3))]:
                for lag in range(5):
                    a = sel & (np.minimum(k,4)==lag)
                    n = int(a.sum())
                    if not n:
                        continue
                    harm = int((a & (y==p) & (y!=q)).sum())
                    fix = int((a & (y!=p) & (y==q)).sum())
                    yield dict(dataset=ds,seed=seed,edge='TAV'[edge//3]+'->'+'TAV'[edge%3],
                               group=group,lag=str(lag) if lag<4 else '4+',n=n,
                               harmed=harm,corrected=fix,net_pp=100*(harm-fix)/n,
                               flips=int((a & (p!=q)).sum()),mean_margin_loss=float(margin[a].mean()),
                               mean_abs_margin_change=float(np.abs(margin[a]).mean()),
                               mean_max_logit_change=float(delta[a].mean()))


if __name__=='__main__':
    records=list(summarize())
    with open('lag.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
