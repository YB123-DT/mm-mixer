import json
import torch
from dialogue_mixer import train as tr
from objective import edges,permute
torch.set_num_threads(1)
cfg=json.load(open('base.json'))
data=tr.CSSDialogueDataset(cfg['training']['pickle'],'iemocap','train')
assert data.dialogue_ids==cfg['train_dialogue_ids']
torch.manual_seed(2025)
loader=tr.DataLoader(data,batch_size=32,collate_fn=tr.collate_dialogues,shuffle=True)
pairs=changed=turns=0
for b in loader:
    mask=b['umask']
    y=b['labels'][mask]
    speakers=b['qmask'].argmax(-1)
    i,j=edges(b)
    ref=[]
    n=0
    for k in range(len(mask)):
        last={}
        for sp in speakers[k,mask[k]].tolist():
            if sp in last and y[last[sp]]!=y[n]:
                ref.append((n,last[sp]))
            last[sp]=n
            n+=1
    assert ref==list(zip(i.tolist(),j.tolist()))
    alt=permute(y,i,j)
    assert torch.equal(alt.sort().values,j.sort().values) and torch.equal(y[alt],y[j])
    pairs+=len(i)
    changed+=int((j!=alt).sum())
    turns+=n
print('first shuffled pass: turns, eligible pairs, reassigned',turns,pairs,changed)
