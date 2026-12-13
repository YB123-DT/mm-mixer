"""Compare validation errors and centered Gram matrices within aligned sessions."""
import csv
from pathlib import Path
from itertools import combinations
import torch

def gram(x):
    x=x.double()
    x=x-x.mean(0)
    g=x@x.T
    return g/g.norm()

def save(name,rows):
    with open(name,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

modes=['baseline','shuffle','tokens','drop','audio1','agree','audio','all_edges']
seeds=[0,1,42]
assert len(list(Path('cache').iterdir()))==96
rows=[]
unions=[]
for fold in range(1,5):
    data={}
    for m in modes:
        for s in seeds:
            y,h,z=torch.load(Path('cache')/f'{m}-Ses0{fold}-iemocap_O2_seed{s}')
            if data:
                assert torch.equal(y,target)
            target=y
            hc=h.clone()
            for k in y.unique():
                hc[y==k]-=h[y==k].mean(0)
            data[m,s]=(z.argmax(1),gram(h),gram(hc))
    for s in seeds:
        p,g,c=data['baseline',s]
        e=p!=y
        for m in modes:
            for t in seeds:
                if t==s and m=='baseline':
                    continue
                q,r,d=data[m,t]
                wrong=q!=y
                both=e&wrong
                rows.append(dict(fold=fold,seed=s,mode=m,other=t,n=len(y),
                    cka=(g*r).sum().item(),within=(c*d).sum().item(),errors=e.sum().item(),
                    other_errors=wrong.sum().item(),common=both.sum().item(),
                    identical_wrong=(both&(p==q)).sum().item(),union=(e|wrong).sum().item(),
                    rescued=(e&~wrong).sum().item(),broken=(~e&wrong).sum().item(),
                    disagree=(p!=q).sum().item()))
        for name,keys in [('O2x3',[('baseline',t) for t in seeds]),
                          ('widex3',[(m,s) for m in ('baseline','shuffle','tokens')]),
                          ('same_seed',[(m,s) for m in modes]),
                          ('all',list(data))] + [ ('trios',[('baseline',s),(a,s),(b,s)])
                              for a,b in combinations(modes[1:],2)]:
            preds=torch.stack([data[k][0] for k in keys])
            missed=(preds!=y).all(0)
            unions.append(dict(fold=fold,seed=s,group=name,members='+'.join(f'{k}-{t}' for k,t in keys),n=len(y),errors=e.sum().item(),
                missed=missed.sum().item(),same_wrong=(missed&(preds==p).all(0)).sum().item()))
save('pairs.csv',rows)
save('oracle.csv',unions)
