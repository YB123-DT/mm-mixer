"""Grouped out-of-fold diagnostic, never used to train O2."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

def evaluate(d,x):
    js=d['js']
    residual=d['mu']-d['p']
    pred=np.zeros_like(js)
    adjust=np.zeros_like(residual)
    for tr,te in GroupKFold(5).split(x,groups=d['doc']):
        model=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=12,max_features=.7,random_state=42,n_jobs=2)
        pred[te]=model.fit(x[tr],js[tr]).predict(x[te])
        adjust[te]=model.fit(x[tr],residual[tr]).predict(x[te])
    return np.array([spearmanr(js,pred).statistic,roc_auc_score(js>=np.quantile(js,.8),pred),
                     1-np.square(residual-adjust).sum()/np.square(residual).sum()])

for ds in ['iemocap','meld']:
    rows=[]
    for s in [0,1,42,43,44]:
        with np.load(ds+str(s)+'.local.npz') as d:
            x=d['base']
            a=evaluate(d,x)
            b=evaluate(d,np.c_[x,d['extra']])
            rows.append(np.r_[a,b,b-a])
            print(ds,s,rows[-1].round(4),flush=True)
    print(ds,'mean',np.mean(rows,0).round(4),flush=True)
