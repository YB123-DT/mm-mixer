"""Run from experiment folder with simplex.py from experiments/o2_view_quality."""
import hashlib
import json
from pathlib import Path
import numpy as np
from simplex import solve, views

def bootstrap(x, lengths):
    # Minimise w'G w on every simplex face, retaining the best feasible minimum.
    errors = 1-x
    g = np.add.reduceat(errors[:,:,None]*errors[:,None,:],
                        np.r_[0,np.cumsum(lengths)[:-1]],axis=0)
    n=len(g)
    counts=np.random.default_rng(42).multinomial(n,np.full(n,1/n),2000)
    gram=np.einsum('bi,ijk->bjk',counts,g)
    best=np.full(len(counts),np.inf)
    weights=np.zeros((len(counts),4))
    for mask in range(1,16):
        idx=[i for i in range(4) if mask & (1<<i)]
        block=gram[:,idx][:,:,idx]
        u=np.linalg.solve(block,np.ones((*block.shape[:2],1)))[:,:,0]
        w=np.zeros_like(weights)
        w[:,idx]=u/u.sum(1,keepdims=True)
        loss=np.einsum('bi,bij,bj->b',w,gram,w)
        ok=(w.min(1)>=0)&(loss<best)
        weights[ok]=w[ok]
        best[ok]=loss[ok]
    assert np.isfinite(best).all()
    return np.percentile(weights,[2.5,97.5],axis=0).tolist()

results={}
splits={}
for ds in ('iemocap','meldA','meldB','show_f1','show_f4','f1','f4'):
    dirs=[Path(f'{ds}_{v}') for v in views]
    if not all((d/'verified.json').exists() for d in dirs):
        continue
    ps=[]
    meta=[]
    for v,d in zip(views,dirs):
        s=json.loads((d/'split.json').read_text())
        rec=json.loads((d/'verified.json').read_text())
        assert s['view']==v and s['seed']==42
        ids=[s[k] for k in ('fit','selection','calibration')]
        assert len(set(sum(ids,[])))==sum(map(len,ids))
        if ds.startswith('show'):
            shows=[{k.rsplit('_',1)[0] for k in subset} for subset in ids]
            assert list(map(len,shows))==[26,4,8] and len(set.union(*shows))==38
        with np.load(d/'private.npz') as f:
            if ps:
                assert ids==splits[ds] and np.array_equal(y,f['y']) and np.array_equal(lengths,f['lengths'])
            else:
                splits[ds]=ids
                y,lengths=f['y'],f['lengths']
            assert sum(lengths)==rec['n']==len(y)==len(f['p']) and len(lengths)==len(ids[2])
            ps.append(f['p'])
        meta.append(dict(view=v,**rec,feature=s['feature_hash'],code=s['source']))
    x=np.stack(ps,1).astype(float)
    assert np.isfinite(x).all() and x.min()>=0 and x.max()<=1
    w,loss,gap=solve(x,'brier')
    assert loss<=((1-x)**2).mean(0).min()+1e-7
    results[ds]=dict(views=views,weights=w.tolist(),brier=loss,gap=gap,
        single=((1-x)**2).mean(0).tolist(),dialogues=list(map(len,ids)),n=len(y),
        split_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        teacher=meta,bootstrap=bootstrap(x,lengths))
    print(ds,len(y),np.round(100*w,2),round(loss,5),np.round(100*np.array(results[ds]['bootstrap'])[:,1],1))
for a,b in [('show_f1','show_f4'),('f1','f4'),('meldA','meldB')]:
    if a in splits and b in splits:
        assert splits[a][1:]==splits[b][1:]
        if a=='meldA':
            assert set(splits[a][0])>set(splits[b][0])
        else:
            assert splits[a][0]==splits[b][0]
            for k in ('lengths','y'):
                assert np.array_equal(*(np.load(f'{ds}_tav/private.npz')[k] for ds in (a,b)))
if len(results)==7:
    Path('weights.json').write_text(json.dumps(results,indent=2)+'\n')
