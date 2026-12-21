"""Retrospective decisions on disjoint dialogues. Run from repository root."""
import numpy as np
from pathlib import Path
import csv
# Import only the annotation reader (score.py runs its own analysis at module scope).
exec(Path('experiments/o2_view_quality/score.py').read_text().split('def score(ds)')[0])
root=Path('../mm_probe_1218')
dest=Path(__file__).parent
raw=Path('../mm_cross1221')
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
    return np.where(mask,-np.inf,p).argmax(-1)

def entropy(p):
    return -(p*np.log(p.clip(1e-15))).sum(-1)

def metrics(indices):
    a=np.stack([np.bincount(10*y[indices]+pred[indices],minlength=100).reshape(10,10) for pred in preds])
    n=a.sum(2)
    wf=(2*n*a.diagonal(axis1=1,axis2=2)/(n+a.sum(1)).clip(1)).sum(1)/indices.sum()
    return np.stack([wf,hits[:,indices&use].mean(1),js[:,indices&valid].mean(1),
                     (preds[:,indices&use]==y[indices&use]).mean(1)],1)

selection=[]
summary=[]
intervals=[]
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
    valid=votes.sum(1)>0
    valid[first]=False
    norm=votes/votes.sum(1,keepdims=True).clip(1)
    for path in sorted(Path('../mm_methods1221').glob(ds+'_*.npz')):
        _,method,seed=path.stem.split('_')
        data=np.load(path)
        np.testing.assert_array_equal(data['y'],y)
        np.testing.assert_array_equal(data['lengths'],l)
        pool.setdefault(method,{})[seed]=(data['p'],data['s'])
    keys='CE KD K4 K5 K6 K7 Z1 Z2 Z3'.split()
    P,S=[np.stack(v).astype(float) for v in zip(*(pool[k][seed] for k in keys for seed in ('0','1','42')))]
    assert np.isfinite(P).all() and np.isfinite(S).all()
    preds=P.argmax(-1)
    hits=human[np.arange(len(y)),rival(P)]
    valid=votes.sum(1)>0
    valid[first]=False
    norm=votes/votes.sum(1,keepdims=True).clip(1)
    js=entropy((P+norm)/2)-(entropy(P)+entropy(norm))/2
    def average(x):return x.reshape(len(keys),3,-1).mean(1)
    weights=np.random.default_rng(42).multinomial(D,np.ones(D)/D,3000)
    counts=np.bincount(doc[use],minlength=D)
    def interval(label,x):
        boot=100*(weights@np.bincount(doc[use],weights=x[use],minlength=D))/(weights@counts)
        intervals.append([ds,label,100*x[use].mean(),*np.percentile(boot,[2.5,97.5])])
    h=average(hits)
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
