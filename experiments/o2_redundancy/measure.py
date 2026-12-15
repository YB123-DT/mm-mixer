"""Analyze precomputed full and dropped input probabilities. No student fitting."""
import csv
from pathlib import Path
import numpy as np
from scipy.special import rel_entr
from sklearn.metrics import f1_score

SEEDS=(0,1,42)
DATA=('iemocap','meld','f1','f2','f3','f4')


def scores(p):
    full=p[:,:,0]
    ablated=p[:,:,1:]
    mid=(full[:,:,None]+ablated)/2
    e=(rel_entr(full[:,:,None],mid)+rel_entr(ablated,mid)).sum(-1)*.5
    e=np.maximum(e,0)
    norm=np.linalg.norm(e,axis=-1,keepdims=True)
    unit=e/np.maximum(norm,1e-15)
    sim=unit@unit.swapaxes(1,2)
    sim[:,np.arange(3),np.arange(3)]=0.
    # Undefined pairwise cosine: use equal weights for the entire utterance.
    weak=(norm[:,:,0]<=1e-12).any(1)
    sim[weak]=0
    w=1/(1+sim.sum(-1))
    return e,unit,sim,w/w.sum(1,keepdims=True),weak


def compare(s,correct,pred,p,y):
    # Restrict the comparison to unanimous votes, then coarsen by GT, confidence and JS.
    q=p.mean(1)
    js=rel_entr(p,q[:,None]).sum(-1).mean(1)
    confidence=p.max(-1).mean(1)
    strata=1000*y+10*np.minimum((confidence*10).astype(int),9)+np.searchsorted(
        np.quantile(js,[.2,.4,.6,.8]),js)
    eligible=(pred==pred[:,:1]).all(1) & np.isfinite(s)
    ok=correct.all(1)
    ids=np.unique(strata)
    weighted=np.zeros(2)
    n=np.zeros(2,int)
    denom=0
    for key in ids:
        mask=eligible & (strata==key)
        a,b=s[mask&ok],s[mask&~ok]
        size=min(len(a),len(b))
        if size:
            n+=len(a),len(b)
            weighted+=size*np.array([a.mean(),b.mean()])
            denom+=size
    return dict(matched_n=denom,eligible_right=n[0],eligible_wrong=n[1],
                matched_right=weighted[0]/denom,matched_wrong=weighted[1]/denom)


def interval(diff,mask,lengths):
    starts=np.cumsum([0]+lengths[:-1])
    total=np.add.reduceat(diff*mask,starts)
    count=np.add.reduceat(mask.astype(int),starts)
    n=len(lengths)
    w=np.random.default_rng(20261215).multinomial(n,np.full(n,1/n),2000)
    size=w@count
    return np.percentile((w@total)[size>0]/size[size>0],[2.5,97.5])


def analyze(ds,split):
    files=[np.load(f'{ds}_{seed}_{split}.npz') for seed in SEEDS]
    y=files[0]['y']
    lengths=files[0]['lengths'].tolist()
    assert len(set(str(f['digest']) for f in files))==3
    assert all(np.array_equal(y,f['y']) and f['lengths'].tolist()==lengths for f in files)
    bank=np.stack([f['p'] for f in files],1).astype(float)
    assert bank.shape[:3]==(len(y),3,4) and bank.min()>=0
    np.testing.assert_allclose(bank.sum(-1),1,atol=3e-7)
    bank/=bank.sum(-1,keepdims=True)
    full=bank[:,:,0]
    e,u,sim,w,weak=scores(bank)
    q=full.mean(1)
    alt=(w[:,:,None]*full).sum(1)
    tv=np.abs(q-alt).sum(1)*.5
    orig=q.argmax(1)
    new=alt.argmax(1)
    pred=full.argmax(-1)
    correct=pred==y[:,None]
    hits=correct.sum(1)
    dominant=e.argmax(-1)
    pairs=np.array([sim[:,i,j] for i,j in [(0,1),(0,2),(1,2)]]).T
    s=pairs.mean(1)
    agree=(dominant==dominant[:,:1]).all(1)
    # Conditional random pairing baseline within true emotion.
    null=0.
    for cls in np.unique(y):
        ix=np.where((y==cls)&~weak)[0]
        if len(ix):
            means=u[ix].mean(0)
            null+=len(ix)*np.mean([(means[i]*means[j]).sum() for i,j in [(0,1),(0,2),(1,2)]])
    same=(pred==pred[:,:1]).all(1)
    diff=~same
    strong=~weak
    stats=dict(dataset=ds,split=split,n=len(y),undefined=int(weak.sum()),
               cosine=s[strong].mean(),null_cos=null/strong.sum(),
               pair_median=np.median(pairs[strong]),pair_gt90=(pairs[strong]>.9).mean(),
               same_dominant=agree[strong].mean(),disagree=int(diff.sum()),
               disagree_cos=s[strong&diff].mean(),disagree_same=agree[strong&diff].mean(),
               right_cos=s[strong&(hits==3)].mean(),wrong_cos=s[strong&(hits==0)].mean(),
               right_n=int((hits==3).sum()),wrong_n=int((hits==0).sum()))
    s[weak]=np.nan
    stats.update(compare(s,correct,pred,full,y))
    i=np.arange(len(y))
    check=(hits==1)&strong
    who=correct.argmax(1)
    low=sim.sum(2).min(1)
    best=np.isclose(sim.sum(2),low[:,None],rtol=0,atol=1e-12)
    hit=best[i,who]/best.sum(1)
    lo,hi=interval(hit,check,lengths)
    two_equal=(pred[:,0]==pred[:,1])|(pred[:,0]==pred[:,2])|(pred[:,1]==pred[:,2])
    minority=check&two_equal
    win_orig=(orig==y)
    win_new=(new==y)
    gap=win_new.astype(float)-win_orig.astype(float)
    l,h=interval(gap,np.ones(len(y),bool),lengths)
    def wf(x):
        return 100*f1_score(y,x,average='weighted')
    delta=abs(w-1/3).max(1)
    obj=dict(dataset=ds,split=split,n=len(y),mean_max_shift=delta.mean(),p95_max_shift=np.quantile(delta,.95),
             mean_tv=tv.mean(),tv95=np.quantile(tv,.95),tv_over_1pct=(tv>.01).mean(),
             changed=int((orig!=new).sum()),fixed=int((gap>0).sum()),lost=int((gap<0).sum()),
             wf1=wf(orig),weighted_wf1=wf(new),acc_delta_lo=l,acc_delta_hi=h,
             true_mass_delta=(alt[i,y]-q[i,y]).mean(),
             baseline_nll=-np.log(q[i,y].clip(1e-30)).mean(),new_nll=-np.log(alt[i,y].clip(1e-30)).mean(),
             sole_right=check.sum(),unique_hit=hit[check].mean(),unique_lo=lo,unique_hi=hi,
             confidence_hit=(full.max(-1).argmax(1)==who)[check].mean(),
             minority_correct=minority.sum(),minority_unique=hit[minority].mean(),
             mean_correct_weight=w[i,who][check].mean(),orig_right=win_orig[check].sum(),
             new_right=win_new[check].sum(),all_wrong_fixed=((hits==0)&~win_orig&win_new).sum())
    assert obj['fixed']+obj['lost']<=obj['changed'] and not (same & (orig!=new)).any()
    return stats,obj


if __name__=='__main__':
    result=[analyze(ds,split) for ds in DATA for split in ('train','test')]
    for k,name in enumerate(('similarity','weighting')):
        with Path(name+'.csv').open('w') as f:
            out=csv.DictWriter(f,fieldnames=result[0][k],lineterminator='\n')
            out.writeheader()
            out.writerows(row[k] for row in result)
