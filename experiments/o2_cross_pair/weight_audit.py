"""Pair, recipient and symmetric inverse-degree sensitivity (fixed graph)."""
import csv
from pathlib import Path
import numpy as np
from experiments.o2_method_choice.inputs import load_dataset, pairs, rival

dest=Path(__file__).parent
rows=[]
schemes=['pair','turn','symmetric']
def weights(i,j):
    d=np.bincount(i)
    a=1/d[i]
    return np.array([np.ones(len(i)),a,(a+1/d[j])/2])

def tally(i,j,values):
    z=doc[i]*D+doc[j]
    return np.array([[np.bincount(z,weights=w*x,minlength=D*D).reshape(D,D)
                      for x in values] for w in weights(i,j)])

def report(label,totals):
    for name,t in zip(schemes,totals):
        den,full,single=t
        effect=full-single
        boot=lambda x: ((W@x)*W).sum(1)
        lo,hi=np.percentile(boot(effect)/boot(den),[2.5,97.5])
        rows.append([ds,label,name,*np.round(100*np.r_[full.sum()/den.sum(),single.sum()/den.sum(),effect.sum()/den.sum(),lo,hi],4)])

for ds in ('iemocap','f4','meld'):
    data=np.load('../mm_probe_1218/'+ds+'.npz')
    y,l,p=data['y'],data['lengths'],data['p']
    s=np.load('../mm_probe_1218/'+ds+'_single.npy')
    D=len(l)
    doc=np.repeat(np.arange(D),l)
    long=np.arange(len(y))-np.repeat(np.r_[0,l.cumsum()[:-1]],l)
    W=np.random.default_rng(42).multinomial(D,np.ones(D)/D,3000).astype(float)
    mask=np.eye(p.shape[-1])[y]
    total=0
    for k in range(3):
        keep=np.arange(3)!=k
        u=s[:3][keep].mean(0)
        r=(p[:3][keep].mean(0)-mask).argmax(-1)
        key=y*100+(u-mask).argmax(-1)
        i,j=np.where((key[:,None]==key)&(doc[:,None]!=doc)&(long[:,None]>0)&(long>0))
        ok=np.abs(u[i]-u[j]).sum(1)<=.1
        i,j=i[ok],j[ok]
        def contrast(v):
            a=(v[k+3]-mask).argmax(-1)[i]
            b=(v[k]-mask).argmax(-1)[i]
            def score(x):return (x==r[i]).astype(float)-(x==r[j])
            return score(a)-score(b)
        total=total+tally(i,j,[1,contrast(p),contrast(s)])
    report('teacher_KD-CE',total)
    if ds=='meld':continue
    y,doc,use,D,_,_,_,pool,human,_=load_dataset(ds)
    i,j=pairs(pool['cdcp']['42'][1],use)
    def hits(scores):
        r=rival(scores)
        return human[i,r[...,i]].astype(float)-human[i,r[...,j]]
    effects={}
    for name in ['CE','KD','css','cdcp','sdt','dialoguernn','K4','K5']:
        if name not in pool:continue
        scores=np.array([v for seed,v in pool[name].items() if (name,seed)!=('cdcp','42')])
        effects[name]=hits(scores).mean(0)
        report(name,tally(i,j,[1,*effects[name]]))
    for a,b in [('KD','CE'),('K4','K5')]:
        report(a+'-'+b,tally(i,j,[1,*(effects[a]-effects[b])]))
    q=np.load('../mm_retrieve1222/'+ds+'/retrieved.npz')
    full,reply=np.load('../mm_decode1222/label/'+ds+'.npz')['out'][:,:,1]
    for scope,valid in [('all',use),('long',use&(long>5))]:
        i,j=pairs(pool['cdcp']['42'][1],valid)
        for name,v in dict(zip(q['choices'],q['out']),full=full).items():
            report(scope+'_'+name,tally(i,j,[1,hits(v),hits(reply)]))
        if ds=="iemocap" and scope=="long":
            draws=np.array([np.load(f"../mm_null1222/{seed}/null.npz")["out"] for seed in (42,0,1)])
            same,cross=hits(draws).mean(0)
            for name,other in [("recent",hits(q["out"][0])),("cross",cross)]:
                report("random3_vs_"+name,tally(i,j,[1,same,other]))
        # A judge using only primary label and a fixed class preference.
        r=rival(q['out'][0])
        table=np.zeros((mask.shape[1],mask.shape[1]))
        for c in range(len(table)):
            idx=y[i]==c
            # Choose a preferred class per stratum to expose any failure of cancellation.
            w=weights(i,j)[1][idx]
            gap=np.bincount(r[i[idx]],weights=w,minlength=len(table))-np.bincount(r[j[idx]],weights=w,minlength=len(table))
            table[c,gap.argmax()]=1
        bias=table[y[i],r[i]]-table[y[i],r[j]]
        vals=100*np.average(np.tile(bias,(3,1)),axis=1,weights=weights(i,j))
        assert np.max(abs(vals[[0,2]]))<1e-9
        print(ds,scope,'class-only counterexample',vals)
with (dest/'weight_audit.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('dataset contrast weight full reply interaction lo hi'.split())
    w.writerows(rows)
