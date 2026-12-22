"""Run from repository root. Frozen full-history judges, identical pairs for both conditions."""
from scipy.stats import rankdata
import os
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


def rank_corr(x,y):
    a,b=[rankdata(z,axis=0)-((len(z)+1)/2) for z in (x,y)]
    scale=np.sqrt((a*a).sum(0)*(b*b).sum(0))
    return np.divide((a*b).sum(0),scale,out=np.full_like(scale,np.nan),where=scale>0)

def evaluate(models,J):
    scores=[]
    h=doc[i]*D+doc[j]
    def boot(x):
        z=np.bincount(h,weights=x,minlength=D*D).reshape(D,D)
        return np.r_[z.sum(),(W@z*W).sum(1)]
    den=boot(np.ones(len(i)))
    assert den.min()>0
    for model in models.values():
        vals=[]
        for pair in model.values():
            row=[]
            for x in pair:
                r=rival(x)
                row.append(100*boot(J[i,r[i]]-J[i,r[j]])/den)
            vals.append(row)
        f,s=np.mean(vals,axis=0)
        scores.append([f,s,f-s])
    return np.array(scores)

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
    i,j=pairs(pool['cdcp']['42'][1],use)
    match_single=pool['cdcp']['42'][1]
    del pool['cdcp']['42']
    target=[x for x in csv.DictReader(open(dest/'results.csv')) if x['protocol']=='shared_42' and x['dataset']==ds]
    H=evaluate(pool,human.astype(float))
    assert len(target)==len(pool)==5
    for line in target:
        k=list(pool).index(line['model'])
        assert len(i)==int(line['pairs'].split('/')[0])
        np.testing.assert_allclose(H[k,:,0],[float(line[m].split()[0]) for m in ('full','single','gain')],atol=.00501)
    if os.environ.get('ALL_TURNS')=='1':
        use=np.ones(len(y),bool)
        use[first]=False
        i,j=pairs(match_single,use)
        print(ds,len(i),len(np.unique(i)))
    for judge in ('sdt','dialoguernn' if ds=='iemocap' else 'css'):
        names=[n for n in pool if n!=judge]
        a=H[[list(pool).index(n) for n in names]]
        for mode in ('soft','hard'):
            votes=[]
            for full,s in pool[judge].values():
                v=np.where(mask,0.,full.astype(float))
                assert v.sum(1).min()>0
                votes.append(v/v.sum(1,keepdims=True) if mode=='soft' else np.eye(v.shape[1])[rival(full)])
            b=evaluate({n:pool[n] for n in names},np.mean(votes,axis=0))
            for n,x,z in zip(names,a,b):
                results.append([ds,judge,mode,n,*np.round(np.r_[x[:,0],z[:,0]],4)])
            rho=rank_corr(a,b)
            for metric,r in zip(['full','single','gain'],rho):
                contrasts.append([ds,judge,mode,metric,*np.round([r[0],*np.nanpercentile(r[1:],[2.5,97.5])],3),
                                  int((np.sign(a[:,2,0])==np.sign(b[:,2,0])).sum())])
for filename,header,rows in [('proxy_scores','dataset judge mode model human_full human_single human_gain proxy_full proxy_single proxy_gain',results),
                             ('proxy_rank','dataset judge mode metric rho low high gain_sign_matches_of_4',contrasts)]:
    with open(dest/(filename+('_all' if os.environ.get('ALL_TURNS')=='1' else '')+'.csv'),'w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)
