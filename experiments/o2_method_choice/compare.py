"""Run from the repository root."""
from inputs import load_dataset, pairs, metrics, rival, dest
import csv
import numpy as np

selection=[]
summary=[]
intervals=[]
for ds in ['iemocap','f4']:
    y,doc,use,D,keys,P,S,pool,human,average=load_dataset(ds)
    weights=np.random.default_rng(42).multinomial(D,np.ones(D)/D,3000)
    counts=np.bincount(doc[use],minlength=D)
    def interval(label,x):
        boot=100*(weights@np.bincount(doc[use],weights=x[use],minlength=D))/(weights@counts)
        intervals.append([ds,label,100*x[use].mean(),*np.percentile(boot,[2.5,97.5])])
    h=average(human[np.arange(len(y)),rival(P)])
    local=average(human[np.arange(len(y)),rival(S)])
    for a,b in [('K4','K7'),('K4','K5'),('KD','CE'),('KD','K4'),('KD','Z3')]:
        x,z=keys.index(a),keys.index(b)
        interval(a+'-'+b+'_full',h[x]-h[z])
        interval(a+'-'+b+'_single',local[x]-local[z])
        interval(a+'-'+b+'_interaction',h[x]-h[z]-local[x]+local[z])
    all_metrics=average(metrics(np.ones(len(y),bool)))
    rng=np.random.default_rng(1221)
    splits=[np.isin(doc,rng.permutation(D)[:D//2]) for _ in range(100)]
    scores=[(average(metrics(t)),average(metrics(~t))) for t in splits]
    for ref in ('42','0','1','sdt'):
        s=pool['sdt']['archive' if ds=='iemocap' else '42'][1] if ref=='sdt' else pool['cdcp'][ref][1]
        i,j=pairs(s,use)
        def advantage(x):
            c=rival(x)
            return average(human[i,c[:,i]].astype(float)-human[i,c[:,j]])
        full,single=advantage(P),advantage(S)
        diff=full-single
        for k,name in enumerate(keys):
            summary.append([ds,ref,name,*(100*all_metrics[k]),100*full[k].mean(),100*single[k].mean(),100*diff[k].mean()])
        for fold,((m,test),t) in enumerate(zip(scores,splits)):
            train=t[i]&t[j]
            hold=~t[i]&~t[j]
            assert train.any() and hold.any()
            for width in (.005,1.):
                eligible=np.flatnonzero(m[:,0]>=m[:,0].max()-width)
                for policy,value in [('wf1',m[:,0]),('hit',m[:,1]),('pair',full[:,train].mean(1)),('gain',diff[:,train].mean(1))]:
                    k=max(eligible,key=lambda a:(value[a],m[a,0]))
                    selection.append([ds,ref,fold,width,policy,keys[k],len(eligible),*(100*test[k]),100*full[k,hold].mean(),100*diff[k,hold].mean()])
for name,rows,header in [('intervals',intervals,'ds contrast pp lo hi'),('selection',selection,'ds ref split width policy method eligible wf1 hit js disputed_acc full gain'),
                         ('summary',summary,'ds ref method wf1 hit js disputed_acc full single gain')]:
    with open(dest/(name+'.csv'),'w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)
