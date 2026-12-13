"""Run on CPU beside the frozen representation cache. Keep sample rows private."""
import json,csv,torch,hashlib,pickle
import numpy as np
from pathlib import Path
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import normalize

base=Path('../MM_Mixer_O2General_20261212/runs')
cache=Path('../MM_Mixer_O2Similarity_20261212/cache')
rows=[]
for f in range(1,5):
    cfg=json.loads((base/f'baseline-Ses0{f}-iemocap_O2_seed0/config.json').read_text())
    if f==1:
        raw=Path(cfg['training']['pickle']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==cfg['pickle_sha256']
        o=pickle.loads(raw,encoding='latin1')
    tr,va=cfg['train_dialogue_ids'],cfg['dev_dialogue_ids']
    assert set(tr).isdisjoint(va) and set(tr+va)==set(o[10])
    stack=lambda j,ids:np.concatenate([o[j][d] for d in ids])
    y=stack(2,va)
    ids=stack(0,va)
    logits=[]
    for p in sorted(cache.glob(f'*-Ses0{f}-*')):
        labels,_,z=torch.load(p,map_location='cpu')
        assert np.array_equal(labels.numpy(),y)
        logits.append(z)
    assert len(logits)==24
    logits=torch.stack(logits)
    top=logits.argmax(2).numpy()
    rank=(logits>logits.gather(2,torch.tensor(y,dtype=torch.long)[None,:,None].expand(24,-1,1))).sum(2).numpy()+1
    conf=logits.softmax(2).amax(2).mean(0).numpy()
    x={m:normalize(stack(j,tr+va).astype(float)) for m,j in zip('TAV',[3,7,8])}
    preds={}
    for name in ['T','A','V','TAV']:
        X=np.hstack([x[m] for m in name])
        model=RidgeClassifier(alpha=1,solver='cholesky').fit(X[:-len(y)],stack(2,tr))
        preds[name]=model.predict(X[-len(y):])
    i=0
    for d in va:
        for j,_ in enumerate(o[2][d]):
            same=(top[:,i]==top[0,i]).all()
            wrong=(top[:,i]!=y[i]).all()
            group='hard' if same and wrong else 'split_wrong' if wrong else 'easy' if (top[:,i]==y[i]).all() else 'mixed'
            rows.append(dict(uid=ids[i],fold=f,y=y[i],pred=np.bincount(top[:,i]).argmax(),group=group,
                top2=(rank[:,i]<=2).mean(),conf=conf[i],shift=int(y[i]!=y[i-1]) if j else -1,
                **{k:v[i] for k,v in preds.items()}))
            i+=1
assert len(rows)==5810 and sum(r['group']=='hard' for r in rows)==731
with open('private.csv','w') as out:
    w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
