"""Recompute fixed-epoch metrics from raw logits, check controls and print three-seed tables."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from sklearn.metrics import f1_score

root=Path('results/o2_losses_20261212')
old=Path('results/dialogue_css_block_order_20261211/runs')
names=('CE','LA25','LA50','LA75','DARTS')
partial='--partial' in sys.argv


def read(path):
    return json.loads(path.read_text())


def metrics(z,y,classes):
    probs=np.exp(z-z.max(1,keepdims=True))
    probs/=probs.sum(1,keepdims=True)
    p=z.argmax(1)
    right=y==p
    confidence=probs.max(1)
    bins=np.minimum(14,(15*confidence).astype(int))
    ece=abs(np.bincount(bins,weights=right-confidence)).sum()/len(y)
    n=len(classes)
    f=f1_score(y,p,labels=np.arange(n),average=None,zero_division=0)
    m=dict(WF1=f1_score(y,p,average='weighted'),ACC=right.mean(),MacroF1=f.mean(),
           ECE=ece,HC_wrong=((confidence>=.75)&~right).mean(),
           HC_wrong_count=int(((confidence>=.75)&~right).sum()))
    m.update(mean_confidence=confidence.mean(),HC_coverage=(confidence>=.75).mean())
    r={k:100*v if k!='HC_wrong_count' else v for k,v in m.items()}
    for j,label in enumerate(classes):
        pos=y==j
        r['F1_'+label]=100*f[j]
        r['LoMa_'+label]=z[pos,j].mean()-z[~pos,j].mean()
        r['neutral_rate_'+label]=100*(p[pos]==classes.index('neutral')).mean()
    return r


rows=[]
for ds in ('iemocap','meld'):
    for seed in (0,1,42):
        ref=old/f'{ds}_O2_seed{seed}'
        y=np.array(read(ref/'best_test_predictions.json')['labels'])
        orig=read(ref/'config.json')
        historical=read(ref/'history.json')
        for method in names:
            folder=root/'runs'/f'{ds}_{method}_{seed}'
            if partial and not (folder/'verified.json').exists():
                continue
            config=read(folder/'config.json')
            proof=read(folder/'verified.json')
            history=read(folder/'history.json')
            assert config['source']=='3bc1288a3581e0ade3df84ed35d35e2969cf03ab'
            assert config['model']==orig['model'] and config['train_counts']==orig['train_class_counts']
            assert config['training']==dict(orig['training'],selection='fixed_early_and_last',output=config['training']['output'])
            assert config['pickle_sha256']==orig['pickle_sha256']
            assert len(history)==len(historical) and np.isfinite(history).all()
            policy=config['policy']
            if method=="CE":
                assert np.allclose(history,[v["train_loss"] for v in historical],rtol=1e-5)
            if method.startswith('LA'):
                assert policy==dict(method='LA',tau=int(method[2:])/100)
            elif method=='DARTS':
                warm=policy['warmup']
                assert warm==len(history)//20 and policy['method']=='DARTS'
                ce=read(root/'runs'/f'{ds}_CE_{seed}'/'history.json')
                assert np.allclose(ce[:warm],history[:warm],rtol=1e-5)
                assert history[warm]!=ce[warm]
            else:
                assert policy==dict(method='CE')
            for tag in ('early','final'):
                info=proof[tag]
                ep=info['epochs']
                assert ep==len(history)//(5 if tag=='early' else 1)
                assert info['exact'] and info['n']==len(y)
                z=np.array(read(folder/(tag+'.json')))
                assert z.shape==(len(y),len(orig['classes'])) and np.isfinite(z).all()
                m=metrics(z,y,orig['classes'])
                assert abs(m['WF1']/100-info['wf1'])<1e-10
                rows.append(dict(dataset=ds,tag=tag,epoch=ep,method=method,seed=seed,
                                 ref_CE_WF1=historical[ep-1]['weighted_f1']*100,**m))

for ds in ('iemocap','meld'):
    subset=[r for r in rows if r['dataset']==ds]
    if not subset:
        continue
    with (root/(ds+'.csv')).open('w') as f:
        w=csv.DictWriter(f,subset[0],lineterminator='\n')
        w.writeheader()
        w.writerows(subset)

for ds in ('iemocap','meld'):
    for tag in ('early','final'):
        for name in names:
            group=[r for r in rows if (r['dataset'],r['tag'],r['method'])==(ds,tag,name)]
            if len(group)!=3:
                assert partial
                continue
            values=[r['WF1'] for r in group]
            keys=['WF1','ACC','MacroF1','ECE','HC_wrong']
            if ds=='meld':
                keys+=['F1_fear','F1_sadness','F1_disgust','F1_neutral']
            print(ds,tag,name,' '.join(f'{v:.3f}' for v in values),'|',
                  ' '.join(f'{np.mean([r[k] for r in group]):.3f}' for k in keys))
