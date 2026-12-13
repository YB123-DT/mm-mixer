"""Fit agreement-error probes on train only. Evaluate held-out ranking, no KD training."""
import csv
import torch
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def features(ds, split):
    d = torch.load(f'evidence/{ds}_{split}.pt',weights_only=True,map_location='cpu')
    p = d['p'].double()
    avg = p.mean(1)
    top, idx = avg.topk(2,dim=1)
    mask = (p.argmax(2)==idx[:,:1]).all(1)
    js = (p*(p.clamp_min(1e-30).log()-avg[:,None].clamp_min(1e-30).log())).sum(-1).mean(1)
    v = d['slots'].double().gather(-1,idx[:,None,None,:].expand(-1,3,3,-1))
    m = v[...,0]-v[...,1]
    s = m/m.abs().sum(-1,keepdim=True).clamp_min(1e-12)
    ranges = s.max(1).values-s.min(1).values
    conflict = torch.minimum(s.max(1).values,-s.min(1).values).max(1).values
    base = torch.cat([avg, top, p.max(-1).values.std(1,keepdim=True),js[:,None],
                      js.clamp_min(1e-12).log()[:,None], d['available'].double(),
                      torch.nn.functional.one_hot(idx[:,0],avg.size(1))],1)
    more = torch.cat([base, ranges,conflict[:,None]],1)
    bad = (idx[:,0]!=d['y'])[mask]
    return base[mask], more[mask], bad.numpy(), conflict[mask]


torch.set_num_threads(1)
rows=[]
for ds in ('iemocap','meld'):
    train, test = [features(ds,s) for s in ('train','test')]
    for i,name in enumerate(('probability','plus_slot')):
        model = make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000))
        model.fit(train[i].numpy(),train[2])
        score = model.predict_proba(test[i].numpy())[:,1]
        rows.append(dict(dataset=ds,model=name,train_n=len(train[2]),test_n=len(test[2]),
                         errors=int(test[2].sum()),auroc=roc_auc_score(test[2],score),
                         ap=average_precision_score(test[2],score)))
        print(rows[-1])
    for t in (0.05,0.1,0.2):
        print(ds,t,float((test[3]>=t).double().mean()))
with open('evidence/probe.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
