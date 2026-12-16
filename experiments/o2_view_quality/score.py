"""From repository root. Bootstrap whole dialogues with fixed checkpoints."""
import json
from pathlib import Path
import re
import numpy as np

private = Path('../.o2_view_quality')
out = Path('results/o2_view_quality')
out.mkdir(exist_ok=True)
views = ['tav','tv','av','ta']
codes = 'hap sad neu ang exc fru'.split()
names = 'Happiness Sadness Neutral Anger Excited Frustration'.split()


def iem(ids,y):
    root = Path('../IEMOCAP_extract/IEMOCAP_full_release/Session5/dialog/EmoEvaluation')
    raw = {}
    for path in root.glob('*.txt'):
        for line in path.read_text(errors='replace').splitlines():
            if line.startswith('['):
                _,uid,label,_ = line.split('\t')
                assert uid not in raw
                raw[uid] = label, []
            elif line.startswith('C-'):
                raw[uid][1].append(set(re.split(r';\s*',line.split('\t')[1].strip())))
    assert len(set(ids))==len(y)
    counts=[]
    for uid,k in zip(ids,y):
        lab,marks=raw[uid]
        assert lab in (codes[k],'xxx'),(lab,k)
        counts.append([sum(n in row for row in marks) if lab!='xxx' else 0 for n in names])
    return np.array(counts)


def score(ds):
    f=np.load(private/(ds+'.npz'))
    y=f['y']
    p=np.stack([f[v] for v in views],1).astype(float)
    assert (p>=0).all() and np.allclose(p.sum(2),1)
    p/=p.sum(2,keepdims=True)
    hot=np.eye(p.shape[-1])[y][:,None,:]
    true=(p*hot).sum(-1)
    alt=p*(1-hot)
    assert (alt.sum(-1)>0).all()
    alt/=alt.sum(-1,keepdims=True)
    nll=-np.log(true.clip(1e-30))
    metrics=dict(nll=nll,brier=(1-true)**2)
    if ds!='meld':
        votes=iem(f['ids'],y) if ds=='iemocap' else f['votes']
        votes=votes*(1-hot[:,0,:])
        active=votes.sum(1)>0
        h=votes/np.maximum(votes.sum(1,keepdims=True),1)
        hit=np.take_along_axis(h,alt.argmax(2),axis=1)>0
        metrics.update(nll_subset=nll,conditional_sq=((alt-h[:,None,:])**2).sum(2),hit=100.*hit)
    lengths=f['lengths']
    assert sum(lengths)==len(y)
    doc=np.repeat(np.arange(len(lengths)),lengths)
    d=dict(n=len(y),dialogues=len(lengths),hashes={v:str(f[v+'_hash']) for v in views})
    rng=np.random.default_rng(42)
    weights=rng.multinomial(len(lengths),np.ones(len(lengths))/len(lengths),3000)
    for key,x in metrics.items():
        valid=np.ones(len(y),bool) if key in ('nll','brier') else active
        totals=np.zeros((len(lengths),5))
        np.add.at(totals,doc[valid],np.column_stack([x[valid],np.ones(valid.sum())]))
        samples=weights@totals
        samples=samples[:,:4]/samples[:,4:]
        delta=samples-samples[:,0:1]
        values=x[valid].mean(0)
        d[key]=dict(n=int(valid.sum()),means=values.tolist(),delta_vs_tav_95=np.quantile(delta,[.025,.975],axis=0).T.tolist())
        print(ds,key,valid.sum(),np.round(values,5),np.round(np.quantile(delta,[.025,.975],axis=0).T[1:],4).tolist())
    return d


report=dict(seed=42,views=views,results={ds:score(ds) for ds in ['iemocap','meld','f1','f4']})
(out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
