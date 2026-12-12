"""Inspect training inputs only. Run on biggpu CPU with the archived CSS loader."""
import json, sys, hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np

base=Path('/data2/yb/multimodalERC/MM_Mixer_O2Iter_20261212')
sys.path.insert(0,str(base/'code'))
from dialogue_mixer.data import CSSDialogueDataset

torch.set_num_threads(1)
report={}
for ds in ['iemocap','meld']:
    cfg=json.loads((base/f'runs/s4-{ds}_O2_seed0/config.json').read_text())
    path=Path(cfg['training']['pickle'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg['pickle_sha256']
    data=CSSDialogueDataset(str(path),ds,'train',dialogue_ids=cfg['train_dialogue_ids'])
    rows=[]
    total=0
    for d in range(len(data)):
        item=data[d]
        t,a=item['t'].double(),item['a'].double()
        assert (item['qmask'].sum(-1)==1).all()
        sp=item['qmask'].argmax(-1)
        ok=(t.norm(dim=-1)>1e-6)&(a.norm(dim=-1)>1e-6)
        total+=len(a)
        sim=F.normalize(t)@F.normalize(t).T
        for i in range(len(a)):
            ids=torch.where(ok[:i]&(sp[:i]==sp[i]))[0]
            if not ok[i] or len(ids)<2:
                continue
            u=a[ids]
            best=sim[i,ids].argmax()
            mean=u.mean(0)
            # Relative error change for a fixed 25% move towards a past audio vector.
            def err(x):
                return ((x-a[i])**2).mean(-1)
            mixed=err(.75*mean+.25*u)
            # Random comparator is expectation over the identical pre-target candidates.
            pair=err(u)
            rows.append([d,err(mean).item(),pair[-1].item(),pair[best].item(),pair.mean().item(),
                         mixed[best].item(),mixed.mean().item(),float(best==len(ids)-1)])
    x=np.asarray(rows)
    result=dict(total=total,eligible=len(x),dialogues=len(data),eligible_dialogues=len(set(x[:,0])),
                sha256=cfg['pickle_sha256'],nearest_is_latest=x[:,7].mean())
    for j,k in enumerate(['mean','latest','nearest','random','mixed_nearest','mixed_random'],1):
        result[k]=x[:,j].sum()/x[:,1].sum()
    rng=np.random.default_rng(42)
    sums=np.stack([np.bincount(x[:,0].astype(int),weights=x[:,j],minlength=len(data)) for j in (1,5,6)],1)
    sample=sums[rng.integers(len(data),size=(2000,len(data)))].sum(1)
    result['mixed_minus_mean_ci']=np.quantile(sample[:,1]/sample[:,0]-1,[.025,.975]).tolist()
    result['mixed_minus_random_ci']=np.quantile((sample[:,1]-sample[:,2])/sample[:,0],[.025,.975]).tolist()
    report[ds]=result
print(json.dumps(report,indent=2))
