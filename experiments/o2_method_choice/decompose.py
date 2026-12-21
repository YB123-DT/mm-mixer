"""Run from repo root after compare.py. Contrast direct and swapped gains on identical edges."""
import csv
from pathlib import Path
import numpy as np

outdir=Path(__file__).parent
rows=[]
from inputs import load_dataset,pairs,rival
for ds in ['iemocap','f4']:
    y,doc,use,D,keys,P,S,pool,human,average=load_dataset(ds)
    W=np.random.default_rng(42).multinomial(D,np.ones(D)/D,3000).astype(float)
    W=np.vstack([np.ones(D),W])
    def sums(values):
        matrix=np.bincount(doc[i]*D+doc[j],weights=values,minlength=D*D).reshape(D,D)
        return ((W@matrix)*W).sum(1)
    def collect(ref,label,direct,swapped):
        vals=np.stack([direct,swapped,direct-swapped])
        rows.append([ds,ref,label,*np.stack([vals[:,0],*np.percentile(vals[:,1:],[2.5,97.5],axis=1)],1).ravel()])
        return vals
    per=[]
    for ref in ['42','0','1','sdt']:
        s=pool['sdt']['archive' if ds=='iemocap' else '42'][1] if ref=='sdt' else pool['cdcp'][ref][1]
        i,j=pairs(s,use)
        mult=100/sums(np.ones(len(i)))
        def support(v):
            c=rival(v)
            return average(human[i,c[:,i]]),average(human[i,c[:,j]])
        f,g=support(P)
        u,v=support(S)
        def score(x):return mult*sums(x)
        scores=[]
        for a,b in [('KD','CE'),('K4','K5'),('K4','K7'),('KD','Z3')]:
            x,z=keys.index(a),keys.index(b)
            def delta(t):return t[x]-t[z]
            for suffix,direct,swapped in [('full',f,g),('history',f-u,g-v)]:
                name=a+'-'+b+'_'+suffix
                scores.append((name,collect(ref,name,score(delta(direct)),score(delta(swapped)))))
        # Each source turn gets equal weight. Retain turns with at least one match.
        weights=1/np.bincount(i)[i]
        main=(keys.index('K4'),keys.index('K5'))
        def balanced(t):
            return 100*sums(weights*(t[main[0]]-t[main[1]]))/sums(weights)
        scores.append(('K4-K5_turn',collect(ref,'K4-K5_turn',balanced(f),balanced(g))))
        # Negative control: only the common primary label drives rival choices.
        # Estimate a lookup on the other half of dialogues for each fold.
        fold=np.random.default_rng(1221).permutation(D)%2
        keep=fold[doc[i]]==fold[doc[j]]
        context,solo=rival(P[3:6].mean(0)),rival(S[3:6].mean(0))
        def majority(c):
            pred=np.zeros_like(y)
            for part in (0,1):
                for k in np.unique(y):
                    train=use&(fold[doc]!=part)&(y==k)
                    pred[(fold[doc]==part)&(y==k)]=np.bincount(c[train]).argmax()
            return pred
        c,b=majority(context),majority(solo)
        assert np.all(c[i[keep]]==c[j[keep]]) and np.all(b[i[keep]]==b[j[keep]])
        direct=100*sums(keep*(human[i,c[i]].astype(float)-human[i,b[i]]))/sums(keep)
        scores.append(('label_only_history',collect(ref,'label_only_history',direct,direct)))
        per.append(scores)
    for t,(name,_) in enumerate(per[0]):
        m=np.mean([x[t][1] for x in per],0)
        collect('mean',name,m[0],m[1])
with (outdir/'decomposition.csv').open('w') as file:
    writer=csv.writer(file,lineterminator='\n')
    writer.writerow('dataset reference contrast direct lo hi swapped swap_lo swap_hi net net_lo net_hi'.split())
    writer.writerows(rows)
