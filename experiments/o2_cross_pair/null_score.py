"""Run python -m experiments.o2_cross_pair.null_score from repo root."""
import csv
from pathlib import Path
import numpy as np
from experiments.o2_method_choice.inputs import load_dataset, pairs, rival

dest=Path(__file__).parent
y,doc,use,D,_,_,_,pool,human,_=load_dataset('iemocap')
cache=np.load('../mm_retrieve1222/iemocap/retrieved.npz')
reply=np.load('../mm_decode1222/label/iemocap.npz')['out'][1,:,1]
long=np.arange(len(y))-np.unique(doc,return_index=True)[1][doc]>5
seeds=[42,0,1]
models={'reply':reply,'recent':cache['out'][0]}
for seed in seeds:
    a=np.load(f'../mm_null1222/{seed}/null.npz')
    np.testing.assert_array_equal(a['y'],y)
    same,cross=a['index'][:,long]
    assert (doc[same]==doc[long,None]).all() and (doc[cross]!=doc[long,None]).all()
    assert sorted(map(tuple,same))==sorted(map(tuple,cross))
    models[f'random{seed}'],models[f'cross{seed}']=a['out']
np.testing.assert_array_equal(models['random42'],cache['out'][1])
W=np.random.default_rng(42).multinomial(D,np.ones(D)/D,3000)
rows=[]
for scope,valid in [('choice',long),('all',np.ones(len(y),bool))]:
    i,j=pairs(pool['cdcp']['42'][1],valid & use)
    count=np.bincount(i,minlength=len(y))
    def draw(x):
        mat=np.bincount(doc[i]*D+doc[j],weights=x,minlength=D*D).reshape(D,D)
        return (W@mat*W).sum(1)
    den=draw(np.ones(len(i)))
    assert den.min()>0
    def measure(p):
        r=rival(p)
        cm=np.bincount(6*y[valid]+p[valid].argmax(1),minlength=36).reshape(6,6)
        n=cm.sum(1)
        wf=(2*n*cm.diagonal()/(n+cm.sum(0)).clip(1)).sum()/n.sum()
        own=human[i,r[i]].astype(float)
        swap=human[i,r[j]].astype(float)
        x=own-swap
        return 100*np.r_[wf,own.mean(),swap.mean(),np.average(x,weights=1/count[i]),x.mean(),draw(x)/den]
    res={k:measure(v) for k,v in models.items()}
    for t in ('random','cross'):
        res[t]=np.mean([res[t+str(s)] for s in seeds],axis=0)
    for k in ['random','cross']:
        for ref in ['recent','reply']+(['cross'] if k=='random' else []):
            res[k+'-'+ref]=res[k]-res[ref]
    for k,z in res.items():
        rows.append([scope,k,len(i),sum(count>0),*np.round(np.r_[z[:5],np.percentile(z[5:],[2.5,97.5])],3)])
with (dest/'null_scores.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('scope policy pairs turns WF1 own swapped turn_balanced_PA PA lo hi'.split())
    w.writerows(rows)
