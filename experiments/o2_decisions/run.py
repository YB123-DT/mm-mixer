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
review=[]
from queue_pairs import queue
pairaudit=[]
annotation=[]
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
    candidates={f'{name}_{k}':v for name,m in pool.items() if name!='cdcp' for k,v in m.items()}
    keys=list(candidates)
    P,S=[np.stack(arr).astype(float) for arr in zip(*candidates.values())]
    preds=P.argmax(2)
    hits=human[np.arange(len(y)),rival(P)]
    js=entropy((P+norm)/2)-(entropy(P)+entropy(norm))/2
    rng=np.random.default_rng(1221)
    splits=[np.isin(doc,rng.permutation(D)[:D//2]) for _ in range(100)]
    # Reference matching is independent of all selectable models.
    for ref in ('42','0','1'):
        i,j=pairs(pool['cdcp'][ref][1],use)
        def contrast(p):
            c=rival(p)
            return human[i,c[:,i]].astype(float)-human[i,c[:,j]]
        fp,sp=contrast(P),contrast(S)
        for fold,train in enumerate(splits):
            assert not set(doc[train])&set(doc[~train])
            edge=train[i]&train[j]
            assert edge.any()
            m=metrics(train)
            test=metrics(~train)
            near=m[:,0]>=m[:,0].max()-.005
            full=fp[:,edge].mean(1)
            gain=full-sp[:,edge].mean(1)
            for policy,score in [('wf1',m[:,0]),('direct',m[:,1]),('vote_js',-m[:,2]),
                                 ('pair',full),('gain',gain)]:
                pick=max(np.flatnonzero(near),key=lambda k:(score[k],m[k,0]))
                selection.append([ds,ref,fold,policy,keys[pick],near.sum(),edge.sum(),*(100*test[pick])])
    # Unlabelled review queue. Anchor on predicted primary, never on gold.
    for k,key in enumerate(keys):
        p,s=P[k],S[k]
        top=preds[k]
        alt=np.where(np.eye(p.shape[-1],dtype=bool)[top],-1,p).argmax(-1)
        alt0=np.where(np.eye(p.shape[-1],dtype=bool)[top],-1,s).argmax(-1)
        row=np.arange(len(y))
        change=p[row,alt]-p[row,alt0]
        policies=['exchange','entropy','confidence']+['random'+str(i) for i in range(10)]
        queues=[queue(y,doc,p,s,first,50,method) for method in policies]
        n=min(map(len,queues))
        for method,q in zip(policies,queues):
            i,j,_,_,a,b,_=zip(*q[:n])
            i,j,a,b=map(np.array,(i,j,a,b))
            assert len(set(i)|set(j))==2*n and np.all(doc[i]!=doc[j]) and np.all(y[i]==y[j])
            assert np.all(a!=b) and np.all(rival(s)[i]==rival(s)[j])
            assert (np.abs(s[i]-s[j]).sum(1)<=.1).all()
            hi,hj=human[i,a],human[j,b]
            cross=human[i,b]|human[j,a]
            pairaudit.append([ds,key,method,n,100*(hi&hj&~cross).mean(),100*(hi&hj).mean(),
                              100*(hi.astype(float)+hj-human[i,b]-human[j,a]).mean()/2])
        # Queue for unlabelled review: symmetric pairs matched using predictions only.
        key0=10*top+alt0
        eligible=np.ones(len(y),bool)
        eligible[first]=False
        strength=np.zeros(len(y))
        count=np.zeros(len(y))
        for group in np.unique(key0):
            ids=np.flatnonzero(eligible&(key0==group))
            ii,jj=np.where(doc[ids,None]!=doc[ids])
            ii,jj=ids[ii],ids[jj]
            ok=np.abs(s[ii]-s[jj]).sum(1)<=.1
            ii,jj=ii[ok],jj[ok]
            gap=p[ii,alt[ii]]-p[ii,alt[jj]]+p[jj,alt[jj]]-p[jj,alt[ii]]
            np.add.at(strength,ii,gap/2)
            np.add.at(count,ii,1)
        strength/=count.clip(1)
        # Annotation assistance after primary is known. No secondary votes at decision time.
        current=rival(s)
        context=rival(p)
        for fold,train in enumerate(splits):
            # Use the model's own exchange test on calibration dialogues.
            left,right=pairs(s,train&use&(top==y)&(s.argmax(1)==y))
            if not len(left):continue
            score=(human[left,context[left]].astype(float)-human[left,context[right]]).mean()
            held=~train&use
            correct=human[row,context]
            local=human[row,current]
            take=correct[train&use].mean()>local[train&use].mean()
            annotation.append([ds,key,fold,len(left),score,held.sum(),100*local[held].mean(),
                100*correct[held].mean(),100*(correct if score>0 else local)[held].mean(),
                100*(correct if take else local)[held].mean(),100*(correct[held]&~local[held]).mean(),
                100*(~correct[held]&local[held]).mean()])
        for fold,train in enumerate(splits[:20]):
            ix=np.flatnonzero(~train&valid)
            for budget in (.1,.2):
                n=int(budget*len(ix))
                for policy,score in [('pair_gap',strength),('entropy',entropy(p)),('uncertainty',1-p.max(1)),
                        ('runner_up',p[row,alt]),('rival_switch',change),
                        ('history_tv',np.abs(p-s).sum(1)/2)]:
                    chosen=ix[np.argsort(-score[ix],kind='stable')[:n]]
                    review.append([ds,key,fold,budget,policy,n,100*use[ix].mean(),100*use[chosen].mean(),
                                   100*(top[chosen]!=y[chosen]).mean()])
    print(ds,len(keys),valid.sum(),use.sum())
for name,rows,header in [('audit',pairaudit,'dataset model method n strict both advantage'),('annotation',annotation,'dataset model split pairs score turns single full exchange direct rescue harm'),('selection',selection,'dataset ref split policy selected eligible pairs wf1 hit js disputed_acc'),
                         ('review',review,'dataset model split budget policy n base precision error')]:
    with open(dest/(name+'.csv'),'w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)
