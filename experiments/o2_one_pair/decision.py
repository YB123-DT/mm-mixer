"""Verify student predictions and separate changed and repeated emotions."""
from pathlib import Path
import sys,json
from sklearn.metrics import f1_score
import torch
import numpy as np
from dialogue_mixer import train as tr
from objective import edges

torch.set_num_threads(1)
ds=sys.argv[1]
cfg=json.load(open('base.json'))
data=tr.CSSDialogueDataset(cfg['training']['pickle'],ds,'test')
assert data.dialogue_ids==cfg['test_dialogue_ids']
loader=list(tr.DataLoader(data,batch_size=32,collate_fn=tr.collate_dialogues))
def pair_indices(batch):
    valid=batch['umask']
    y=batch['labels'][valid]
    start=torch.zeros_like(y,dtype=torch.bool)
    n=0
    for row,v in zip(batch['qmask'],valid):
        seen=set()
        for s in row[v].argmax(1).tolist():
            start[n]=s not in seen
            seen.add(s)
            n+=1
    i,j=edges(batch)
    group=start.long()
    group[i]=2
    return y,group
ys,groups=zip(*(pair_indices(b) for b in loader))
y=torch.cat(ys).numpy()
g=torch.cat(groups).numpy()
print(ds,'repeat, first, shift counts',np.bincount(g))
base=Path('../../O2_CountPure1219')/ds/'1'
out=[]
for arm in [0,1,2]:
    results=[]
    for s in [0,1,42]:
        if arm==0:
            d=base/str(s)/'runs'/f'{ds}_O2_seed{s}'
            rec=json.load(open(d/'best_test_predictions.json'))
            np.testing.assert_array_equal(y,rec['labels'])
            pred=np.array(rec['predictions'])
            target=rec['weighted_f1']
        else:
            d=Path(f'student_{arm}_{s}')
            assert (d/'verified').exists()
            net=tr.build_model(tr.MixerConfig(**cfg['model']))
            net.load_state_dict(torch.load(d/f'{s}_best.pt',map_location='cpu',weights_only=True))
            net.eval()
            with torch.no_grad():
                pred=torch.cat([net(b)['logits'][b['umask']].argmax(-1) for b in loader]).numpy()
            target=json.load(open(d/'best.json'))['wf1'][str(s)]
        np.testing.assert_allclose(f1_score(y,pred,average='weighted'),target,atol=1e-6)
        print('class F1',arm,s,(100*f1_score(y,pred,average=None)).round(3))
        results.append(100*np.r_[target,[(pred[g==k]==y[g==k]).mean() for k in range(3)]])
    out.append(np.stack(results))
    print(arm,'WF1 repeat first shift ACC',np.round(results,3),'mean',np.mean(results,0).round(3),'WF1 sd',out[-1][:,0].std(ddof=1).round(3))
for k in [0,2]:
    print('real minus',k,(out[1]-out[k]).mean(0).round(3))
