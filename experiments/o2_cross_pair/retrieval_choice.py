"""Retrospective retrieval selection on disjoint dialogues, run from repository root."""
import csv
import numpy as np
from pathlib import Path
from experiments.o2_method_choice.inputs import load_dataset, pairs, rival

dest = Path(__file__).parent
names = ['recent','random','semantic','emotion']
metrics = ['WF1','matched_WF1','human_hit','PA']
rows = []

def wf(idx):
    result = []
    for pred in predictions:
        cm = np.bincount(10*y[idx]+pred[idx], minlength=100).reshape(10,10)
        n = cm.sum(1)
        result.append(100*(2*n*cm.diagonal()/(n+cm.sum(0)).clip(1)).sum()/len(idx))
    return result

def evaluate(side):
    ok = side[doc] & scope
    within = ok[i] & ok[j]
    u,v = i[within],j[within]
    assert len(u)>0
    hit = ok & use
    delta = human[u,r[:,u]].astype(float)-human[u,r[:,v]]
    pa = delta.mean(1)
    d = np.bincount(u)
    turn = np.average(delta,axis=1,weights=1/d[u])
    symmetric = np.average(delta,axis=1,weights=1/d[u]+1/d[v])
    return np.column_stack([wf(np.flatnonzero(ok)),wf(np.unique(u)),
                            100*human[hit.nonzero()[0],r[:,hit]].mean(1),100*pa,100*turn,100*symmetric])

with (dest/'retrieval.csv').open() as f:
    check = {(a['dataset'],a['scope'],a['policy']):a for a in csv.DictReader(f)}
for ds in ['iemocap','f4']:
    y,doc,use,D,_,_,_,pool,human,_ = load_dataset(ds)
    q = np.load('../mm_retrieve1222/'+ds+'/retrieved.npz')
    np.testing.assert_array_equal(q['y'],y)
    out = q['out'][[list(q['choices']).index(k) for k in names]]
    predictions = out.argmax(2)
    r = rival(out)
    long = np.arange(len(y))-np.unique(doc,return_index=True)[1][doc]>5
    for label,scope in [('table4',np.ones(len(y),bool)),('choice',long)]:
        i,j = pairs(pool['cdcp']['42'][1],use & scope)
        all_scores = evaluate(np.ones(D,bool))
        for name,x in zip(names,all_scores):
            a = check[ds,label,name]
            np.testing.assert_allclose(x[[0,1,3]],[float(a[k]) for k in ('WF1','matched_WF1','A')],atol=.00051)
        rng = np.random.default_rng(42)
        selected = []; picks = []
        for _ in range(100):
            side = rng.permutation(D)<D//2
            a,b = evaluate(side),evaluate(~side)
            for train,test in [(a,b),(b,a)]:
                near = train[:,0] >= train[:,0].max() - 0.5
                tie = np.argmax(np.where(near,train[:,3],-np.inf))
                picks.append([np.argmax(train[:,k]) for k in (0,3,1,2)]+[0,tie,np.argmax(train[:,4]),np.argmax(train[:,5])])
                selected.append(test[picks[-1]])
        scores = np.array(selected)
        for k,policy in enumerate(['WF1','PA','matched_WF1','human_hit','always_recent','within_0.5_PA','turn','symmetric']):
            rows.append([ds,label,policy,*scores[:,k,:4].mean(0).round(3),*np.bincount(np.array(picks)[:,k],minlength=4)])

with (dest/'retrieval_choice.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['ds','scope','selector',*metrics,*names])
    w.writerows(rows)
