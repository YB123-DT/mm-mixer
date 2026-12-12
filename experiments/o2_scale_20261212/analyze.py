"""Aggregate O2 replay exports. Usage: python analyze.py CACHE REPORT_DIR"""
import csv
import hashlib
import json
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np

cache, dest = map(Path, sys.argv[1:])
tables = defaultdict(list)
samples = defaultdict(list)
audit = json.loads((dest/'audit.json').read_text())
assert audit['script'] == hashlib.sha256(Path(__file__).with_name('replay.py').read_bytes()).hexdigest()
assert len(audit['runs']) == 6


def stats(x):
    x = x.astype(float)
    if not len(x):
        return dict(n=0, mean=None, sd=None, median=None, p90=None)
    return dict(n=len(x), mean=x.mean(), sd=x.std(), median=np.median(x), p90=np.percentile(x,90))


def analyze(run):
    ds, seed = run['dataset'], run['seed']
    path = cache / (Path(run['run']).name+'.npz')
    assert hashlib.sha256(path.read_bytes()).hexdigest() == run['export']
    data = np.load(path)
    y, z, a, norms, part, gram, wn, b, names, ids = [data[k] for k in
        'y z a norms part gram wn bias classes ids'.split()]
    row = dict(dataset=ds,seed=seed)
    i = np.arange(len(y))
    p,q = (-z).argsort(1)[:,:2].T
    conf = 1 / np.exp(z-z[i,p,None]).sum(1)
    hi = conf >= .75
    right = p == y
    pairs = [(0,4),(3,5),(1,5)] if ds=='iemocap' else [(5,6)]
    near = np.array([tuple(sorted((x,t))) in pairs for x,t in zip(p,y)])
    groups = dict(all=i>=0, correct=right, wrong=~right, hc_right=hi&right, hc_wrong=hi&~right,
                  hc_top2=hi&(q==y), hc_near_top2=hi&(q==y)&near,
                  hc_to_neutral=hi&~right&(names[p]=='neutral'))
    g = np.diag(gram)
    assert np.allclose(g,(wn**2).sum(1))
    gap = z[i,p]-z[i,q]
    delta = part[i,p]-part[i,q]
    db = b[p]-b[q]
    assert np.max(abs(delta.sum(1)+db-gap)) < 1e-4
    h = np.linalg.norm(norms[:,-1],axis=1)
    dw = np.sqrt(g[p]+g[q]-2*gram[p,q])
    d = gap/(dw+1e-12)
    cos = delta.sum(1)/(h*dw+1e-12)
    assert (abs(cos)<=1+1e-9).all()
    # Same directions, same bias, single reference radius per checkpoint.
    fixed = (z-b)*np.median(h)/h[:,None]+b
    cf = 1/np.exp(fixed-fixed.max(1,keepdims=True)).sum(1)
    share = norms[:,-1].max(1)**2/h**2
    measures = dict(h=h, confidence=conf, gap=gap, distance=d, direction=cos,
                    weight_distance=dw, bias_gap=db, max_energy_share=share,
                    fixed_norm_conf=cf, fixed_norm_flip=fixed.argmax(1)!=p,
                    fixed_norm_below75=cf<.75, bias_free_reversal=delta.sum(1)<0)
    for c,name in enumerate(names):
        pos = y==c
        col = z[:,c]
        lo = col[pos].mean()-col[~pos].mean()
        tables['classes'].append(dict(**row,label=name,n=pos.sum(),w=np.sqrt(g[c]),bias=b[c],
            wT=wn[c,0],wA=wn[c,1],wV=wn[c,2],abs_logit=abs(col).mean(),
            pos=col[pos].mean(),neg=col[~pos].mean(),LoMa=lo,
            true_vs_other=(col[pos]-(z[pos].sum(1)-col[pos])/(len(g)-1)).mean(),
            accuracy=right[pos].mean(),neutral_rate=(names[p[pos]]=='neutral').mean(),
            neutral_without_bias=(names[(z[pos]-b).argmax(1)]=='neutral').mean(),
            abs_T=abs(part[:,c,0]).mean(),abs_A=abs(part[:,c,1]).mean(),abs_V=abs(part[:,c,2]).mean()))
    neutral = list(names).index("neutral")
    for c,name in enumerate(names):
        if c == neutral:
            continue
        for label,idx in [("all",y==c),("to_neutral",(y==c)&(p==neutral)),("hc_to_neutral",(y==c)&(p==neutral)&hi)]:
            if not idx.any():
                continue
            t,au,v = (part[idx,neutral]-part[idx,c]).mean(0)
            tables["neutral_pairs"].append(dict(**row,label=name,group=label,n=idx.sum(),T=t,A=au,V=v,
                bias=b[neutral]-b[c],gap=(z[idx,neutral]-z[idx,c]).mean()))
    for group,mask in groups.items():
        if not mask.any():
            continue
        key = dict(**row,group=group)
        tables['geometry'].append(dict(**key,n=mask.sum(),
            pearson=np.corrcoef(h[mask],conf[mask])[0,1] if mask.sum()>1 else None,
            **{k:x[mask].mean() for k,x in measures.items()}))
        for k,x in measures.items():
            tables['distributions'].append(dict(**key,metric=k,**stats(x[mask])))
        for m,label in enumerate('TAV'):
            metrics = dict(M1=norms[:,0,m],M2=norms[:,1,m],exit=norms[:,2,m],
                           abs_all=abs(part[:,:,m]).mean(1),abs_top1=abs(part[i,p,m]),
                           abs_true=abs(part[i,y,m]),signed_margin=delta[:,m],abs_margin=abs(delta[:,m]))
            for subset,idx in [('total',mask),('present',mask&a[:,m]),('complete',mask&a.all(1))]:
                for k,x in metrics.items():
                    tables['modalities'].append(dict(**key,subset=subset,modality=label,metric=k,**stats(x[idx])))
    samples[ds].append((ids,groups,measures,y,z,names))
    # Exact ordered-pair matching within each checkpoint, weighted by error count.
    for tag,errors in [('wrong',hi&~right),('near_top2',hi&near&(q==y))]:
        idxs,weights = [],[]
        pair = p*len(names)+q
        for code in np.unique(pair[errors]):
            err = (pair==code)&errors
            ref = (pair==code)&hi&right
            if ref.any():
                idxs.extend([err,ref])
                weights.append(err.sum())
        if weights:
            for k in ('h','direction','distance','gap','max_energy_share'):
                u,v = np.average(np.array([measures[k][ix].mean() for ix in idxs]).reshape(-1,2),
                                 axis=0,weights=weights)
                tables['matched'].append(dict(**row,cohort=tag,metric=k,covered=sum(weights),
                                              total=errors.sum(),wrong=u,right=v,delta=u-v))
    true_direction = (part[i,p]-part[i,y]).sum(1)
    assert (true_direction[hi&~right] > 0).all()


for run in audit['runs']:
    analyze(run)

# Resample whole dialogues jointly for all seeds, then average the three paired contrasts.
for ds, records in samples.items():
    ids0 = records[0][0]
    labels, index = np.unique(ids0, return_inverse=True)
    rng = np.random.default_rng(20261212)
    boot = rng.multinomial(len(labels),np.ones(len(labels))/len(labels),size=3000)
    def mean(x,mask):
        num = np.bincount(index,weights=x*mask)
        den = np.bincount(index,weights=mask)
        count = boot@den
        return np.r_[num.sum()/den.sum(),(boot@num)/np.where(count,count,np.nan)]
    diffs = defaultdict(list)
    for ids,groups,measures,y,z,names in records:
        assert np.array_equal(ids,ids0) and np.array_equal(y,records[0][3])
        for k in ['h','max_energy_share','gap','distance','direction']:
            x = measures[k]
            diffs['hc_wrong_minus_right_'+k].append(mean(x,groups['hc_wrong'])-mean(x,groups['hc_right']))
        if ds=='meld':
            loma = [mean(col,y==c)-mean(col,y!=c) for c,col in enumerate(z.T)]
            for c in (2,3,5):
                diffs['LoMa_neutral_minus_'+names[c]].append(loma[0]-loma[c])
    for k,values in diffs.items():
        x = np.mean(values,0)
        low,high = np.nanpercentile(x[1:],[2.5,97.5])
        tables['contrasts'].append(dict(dataset=ds,metric=k,estimate=x[0],lower=low,upper=high))
for name, rows in tables.items():
    with (dest/(name+'.csv')).open('w') as f:
        writer = csv.DictWriter(f,rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
