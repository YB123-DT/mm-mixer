"""From repo root with private prediction exports; no model fitting."""
import csv
from pathlib import Path
import numpy as np
exec(Path('experiments/o2_view_quality/score.py').read_text().split('def score(ds)')[0])
root=Path('../mm_probe_1218')
dest=Path(__file__).parent
raw=Path('../mm_cross1221')
results=[]
contrasts=[]

def pairs(single,keep):
    key=10*y+rival(single)
    left=[];right=[]
    for k in np.unique(key[keep]):
        ids=np.flatnonzero(keep & (key==k))
        i,j=np.where(doc[ids,None]!=doc[ids])
        i,j=ids[i],ids[j]
        ok=np.abs(single[i]-single[j]).sum(1)<=.1
        left.append(i[ok]);right.append(j[ok])
    return np.concatenate(left),np.concatenate(right)

def rival(p):
    return np.where(mask,-np.inf,p).argmax(1)

def measure(label,models,shared=None,reference=None):
    arrays=[];counts=[];wf=[];direct=[]
    for seed,(p,s) in models.items():
        pred=p.argmax(1)
        mat=np.bincount(y*10+pred,minlength=100).reshape(10,10)
        n=mat.sum(1)
        wf.append(100*(2*n*mat.diagonal()/np.maximum(1,n+mat.sum(0))).sum()/len(y))
        direct.append(100*human[use,rival(p)[use]].mean())
        i,j=shared if shared is not None else pairs(s,use&(pred==y)&(s.argmax(1)==y))
        assert len(i)>0 and (y[i]==y[j]).all() and (doc[i]!=doc[j]).all()
        counts.append((len(i),len(np.unique(i))))
        def score(z):
            r=rival(z)
            if reference is not None:
                other=rival(reference)
                return (r[i]==other[i]).astype(float)-(r[i]==other[j])
            return human[i,r[i]].astype(float)-human[i,r[j]]
        f,g=score(p),score(s)
        if shared is None:assert not g.any()
        def tally(v):
            return np.bincount(doc[i]*D+doc[j],weights=v,minlength=D*D).reshape(D,D)
        z=np.stack([tally(v) for v in (np.ones(len(i)),f,g,f-g)])
        b=(z@W.T*W.T).sum(1)
        arrays.append(np.c_[z.sum((1,2)),b])
    a=np.stack(arrays)
    valid=(a[:,0]>0).all(0)
    v=100*(a[:,1:,valid]/a[:,:1,valid]).mean(0)
    if reference is None and shared is not None and label in ("CE","KD") and len(models)==3:
        diff[label]=v
    fmt=lambda x:f'{x[0]:.2f} [{np.percentile(x[1:],2.5):.2f},{np.percentile(x[1:],97.5):.2f}]'
    return [ds,label,','.join(map(str,models)),round(np.mean(wf),3),round(np.mean(direct),3),
            '/'.join(str(x) for x,_ in counts),'/'.join(str(x) for _,x in counts),int(valid.sum()-1),*map(fmt,v)]

for ds in ['iemocap','f4']:
    data=np.load(root/f'{ds}.npz')
    y=data['y'].astype(int);l=data['lengths'];D=len(l)
    doc=np.repeat(np.arange(D),l)
    first=np.r_[0,l.cumsum()[:-1]]
    p=data['p'];single=np.load(root/f'{ds}_single.npy')
    if ds=='iemocap':
        ref=np.load(private/'iemocap.npz')
        np.testing.assert_array_equal(ref['y'],y)
        votes=iem(ref['ids'],y)
        names=[k.rsplit('_',1)[0] for k in ref['ids'][first]]
    else:votes=np.load(root/'private_votes.npy')
    mask=np.eye(p.shape[2],dtype=bool)[y]
    human=(votes>0)&~mask
    use=human.any(1);use[first]=False
    assert use.sum()==(1121 if ds=='iemocap' else 2197)
    W=np.random.default_rng(42).multinomial(D,np.ones(D)/D,3000).astype(float)
    pool={k:{str(seed):(p[j+i],single[j+i]) for i,seed in enumerate([0,1,42])} for k,j in [('CE',0),('KD',3)]}
    for path in sorted(raw.glob(ds+'_*.npz')):
        _,name,seed=path.stem.split('_')
        r=np.load(path)
        ix=np.arange(len(y))
        if ds=='iemocap':
            lookup=dict(zip(r['ids'],np.split(ix,r['lengths'].cumsum()[:-1])))
            ix=np.concatenate([lookup[k] for k in names])
            assert [len(lookup[k]) for k in names]==list(l)
        else:
            np.testing.assert_array_equal(l,r['lengths'])
            assert list(r['ids'])==sorted(r['ids'])
        np.testing.assert_array_equal(y,r['y'][ix])
        pool.setdefault(name,{})[seed]=(r['p'][ix],r['s'][ix])
    for name,m in pool.items():
        for seed,(full,s) in m.items():
            np.testing.assert_allclose(full[first],s[first],atol=3e-5)
            for x in full,s:np.testing.assert_allclose(x.sum(1),1,atol=2e-5)
            results.append(['own_seed',*measure(name,{seed:(full,s)})])
        results.append(['own',*measure(name,m)])
    for refseed in ['42','0','1','sdt']:
        ref=pool['sdt']['archive' if ds=='iemocap' else '42'] if refseed=='sdt' else pool['cdcp'][refseed]
        diff={}
        shared=pairs(ref[1],use)
        for name,m in pool.items():
            if refseed=='sdt' and name=='sdt':continue
            subset={k:v for k,v in m.items() if name!='cdcp' or k!=refseed}
            results.append(['shared_'+refseed,*measure(name,subset,shared)])
            results.append(['judge_'+refseed,*measure(name,subset,shared,ref[0])])
            if refseed=='42':
                for k,v in subset.items():
                    results.append(['shared_seed',*measure(name,{k:v},shared)])
        delta=diff['KD'][2]-diff['CE'][2]
        contrasts.append([ds,refseed,len(shared[0]),*np.round([delta[0],*np.percentile(delta[1:],[2.5,97.5])],3)])
with open(dest/'interaction.csv','w') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['dataset','reference','pairs','KD-CE gain','lo','hi']);w.writerows(contrasts)
with open(dest/'results.csv','w') as f:
    w=csv.writer(f,lineterminator="\n");w.writerow('protocol dataset model seeds wf1 direct_hit pairs turns bootstrap full single gain'.split());w.writerows(results)
