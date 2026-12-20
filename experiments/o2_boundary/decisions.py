"""Contrast ranking, binary decisions at zero margin and multiclass outcomes."""
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

def metrics(p,y):
    n=np.bincount(y)
    pred=p.argmax(-1)
    tp=np.bincount(y[pred==y],minlength=len(n))
    wf1=2*(n*tp/(n+np.bincount(pred,minlength=len(n)))).sum()/len(y)
    pairs=[]
    for i,j in combinations(range(len(n)),2):
        d=np.log(p[:,i].astype(float))-np.log(p[:,j].astype(float))
        a,b=d[y==i],d[y==j]
        auc=(rankdata(np.r_[a,b])[:len(a)].mean()-(len(a)+1)/2)/len(b)
        pairs.append([auc,((a>=0).mean()+(b<0).mean())/2])
    return 100*np.r_[np.mean(pairs,0),np.mean(tp/n),wf1]

for ds in ['iemocap','meld','f4']:
    ref=np.load('../mm_probe_1218/'+ds+'.npz')
    g=dict(np.load('../mm_boundary_private/'+ds+'_entropy.npz'))
    g['full']=ref['p'][3:]
    values={name:np.stack([metrics(p,ref['y']) for p in runs]) for name,runs in g.items()}
    print(ds,'pair AUC, pair balanced accuracy, multiclass recall macro, WF1')
    for name,x in values.items():print(name,x.mean(0).round(3))
    for a,b in [('K4','K7'),('full','K4'),('full','K7')]:
        if b in g:print(a,b,(values[a]-values[b]).round(3))
    # Top-k recall decomposition. Pair accuracy equals mean recall@k, k=1..C-1.
    def curve(p):
        y=ref['y']
        w=1/np.bincount(y)[y]
        r=(p>p[np.arange(len(y)),y,None]).sum(1)
        return 100*np.average(r[:,None]<np.arange(1,p.shape[1]),axis=0,weights=w)
    curves={name:np.stack([curve(p) for p in runs]) for name,runs in g.items()}
    for name,c in curves.items():
        np.testing.assert_allclose(c.mean(1),values[name][:,1],atol=.0001)
    for a,b in [('K4','K7'),('full','K4')]:
        if b in g:
            diff=curves[a]-curves[b]
            print(a,b,'macro recall change at k=1..C-1',diff.mean(0).round(3))
    if 'K7' in g:
        y=ref['y']
        lengths=ref['lengths']
        ids=np.repeat(np.arange(len(lengths)),lengths)
        w=np.random.default_rng(42).multinomial(len(lengths),np.ones(len(lengths))/len(lengths),3000)
        def draws(p):
            n=p.shape[1]
            cm=np.zeros((len(lengths),n,n))
            np.add.at(cm,(ids,y,p.argmax(1)),1)
            m=(w@cm.reshape(len(lengths),-1)).reshape(-1,n,n)
            counts=m.sum(2)
            assert counts.min()>0
            tp=np.diagonal(m,axis1=1,axis2=2)
            return 100*np.stack([(tp/counts).mean(1),(2*counts*tp/(counts+m.sum(1))).sum(1)/counts.sum(1)])
        delta=np.mean([draws(a)-draws(b) for a,b in zip(g['K4'],g['K7'])],0)
        print('K4-K7 paired 95% dialogue intervals for macro recall and WF1',np.percentile(delta,[2.5,97.5],axis=1).T.round(3))
        # Select a fixed challenger using teachers only. Hits use the same challenger for both students.
        q=ref['p'][:3].mean(0)
        idx=np.arange(len(y))
        q[idx,y]=-1
        rival=q.argmax(1)
        def beat(p):
            return p[idx,y]>p[idx,rival]
        gap=np.mean([beat(a).astype(float)-beat(b) for a,b in zip(g['K4'],g['K7'])],0)
        boot=100*(w@np.bincount(ids,weights=gap))/(w@lengths)
        print('K4-K7 beat teacher rival pp and interval',np.round(np.r_[100*gap.mean(),np.percentile(boot,[2.5,97.5])],3))
        for name in ['K4','K7','full']:
            wins=np.stack([beat(p) for p in g[name]])
            hits=g[name].argmax(-1)==y
            assert np.all(~hits | wins)
            print(name,'miss teacher rival, beat rival but miss top1, correct (%)',
                  np.round(100*np.array([(~wins).mean(),(wins & ~hits).mean(),hits.mean()]),3))
