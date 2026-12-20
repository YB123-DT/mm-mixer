"""Does a teacher select a held-out error better than student rivals?"""
import csv
import numpy as np

with open('experiments/o2_rival_audit/by_seed.csv') as f:
    archive=list(csv.DictReader(f))
for ds in ['iemocap','meld','f4']:
    a=np.load('../mm_probe_1218/'+ds+'.npz')
    t,s=np.split(a['p'].astype(float),2)
    y=a['y']
    doc=np.repeat(np.arange(len(a['lengths'])),a['lengths'])
    mask=np.eye(t.shape[-1])[y]
    def rival(x):
        return (x-mask).argmax(-1)
    print(ds)
    for split in ['train','test']:
        rows=[r for r in archive if r['ds']==ds and r['split']==split and r['group']=='error']
        assert len(rows)==3
        print(split,'mismatch on errors %',np.round([float(r['mismatch'])*100 for r in rows],2))
    weights=np.random.default_rng(42).multinomial(len(a['lengths']),np.ones(len(a['lengths']))/len(a['lengths']),3000)
    for target in ['KD','KD-single','KD-all-vs-single']:
        counts=[]
        for k in range(3):
            others=np.arange(3)!=k
            pred=s[k].argmax(-1)
            err=pred!=y
            teacher=rival(t[others].mean(0))
            student=rival(s[others].mean(0))
            if 'all' in target: teacher=rival(t.mean(0))
            hit=(student==pred) if target=="KD" else (rival(s[others])==pred).mean(0)
            diff=(teacher==pred).astype(int)-hit
            if 'all' in target:
                right=t.mean(0).argmax(1)==y
                print('net on teacher correct / wrong',diff[err & right].sum(),diff[err & ~right].sum())
            def group(v):
                return np.bincount(doc,weights=err*v,minlength=len(a['lengths']))
            counts.append([group(1),group(teacher==pred),group(hit),group(diff.clip(min=0)),group((-diff).clip(min=0))])
        c=np.array(counts)
        n,h,u,w,l=c.sum((0,2))
        pooled=c.sum(0)
        draws=100*(weights@(pooled[1]-pooled[2]))/(weights@pooled[0])
        print(target,'errors, T-only, S-only',int(n),w,l,'hit T/S, gap pp and conditional CI',np.round(np.r_[100*h/n,100*u/n,100*(h-u)/n,np.percentile(draws,[2.5,97.5])],3),'seed net',(c[:,3]-c[:,4]).sum(1))
