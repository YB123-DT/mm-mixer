import sys
from pathlib import Path
import torch
import candidate

original=candidate.construct
def matched(p,y,mode,seed):
    assert mode=='K7'
    t,_=original(p,y,'K4',seed)
    old=torch.load(Path('../../O2_Candidate_20261214')/f'meld_K4_{seed}/meld.pt',weights_only=False)
    assert torch.equal(torch.cat([x[0] for x in old.values()]),t)
    idx=torch.arange(len(y))
    py=t[idx,y]
    group=y*51+(py*50).floor().long()
    donor=idx.clone()
    gen=torch.Generator().manual_seed(20261214+seed)
    for g in group.unique():
        rows=idx[group==g]
        donor[rows]=rows[torch.randperm(len(rows),generator=gen)]
    assert torch.equal(group,group[donor]) and torch.equal(idx,donor.sort().values)
    t[idx,y]=-1
    best=t.argmax(1)
    t[idx,y]=py
    q=torch.zeros_like(t)
    q[idx,best[donor]]=1-py
    q[idx,y]=py
    assert torch.equal(t.sort(1).values,q.sort(1).values)
    changed=best[donor]!=best
    print('changed, mass, mean gap',changed.float().mean().item(),float((1-py)[changed].sum()/(1-py).sum()),float((py-py[donor]).abs().mean()))
    return q,int((~changed).sum())

candidate.construct=matched
candidate.kd.ALPHA=1.
torch.set_num_threads(1)
candidate.prepare('meld','K7',int(sys.argv[1]))
