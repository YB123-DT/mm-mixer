"""Check fixed and peak predictions, recording valid-slot gain statistics."""
from run import *
from dialogue_mixer.train import move_batch
import csv
import numpy as np
from sklearn.metrics import roc_auc_score
os.environ['AXIS_MODE']='baseline'
torch.set_num_threads(1)
rows=[]

@torch.inference_mode()
def measure(p):
    mode,session,key=p.name.split('-')
    os.environ['HEAD_GATE']=mode
    c=read(p/'config.json')
    t=c['training']
    model=build_model(MixerConfig(**c['model'])).cuda().eval()
    data=CSSDialogueDataset(t['pickle'],'iemocap','dev',dialogue_ids=c['dev_dialogue_ids'])
    batches=[move_batch(b,'cuda') for b in DataLoader(data,batch_size=32,collate_fn=collate_dialogues)]
    for point in ('fixed','best_dev'):
        ck=torch.load(p/(point+'.pt'),map_location='cpu')
        model.load_state_dict(ck if point=='fixed' else ck['model'],strict=True)
        ref=read(p/(point+'_predictions.json'))
        pred,labels,gains,valid=[],[],[],[]
        for b in batches:
            o=model(b)
            mask=b['umask']
            pred.extend(o['logits'][mask].argmax(-1).tolist())
            labels.extend(b['labels'][mask].tolist())
            valid.append(o['available'][mask].cpu())
            batch=[]
            for block in model.blocks:
                gain=block.temporal.last_gain
                bs,l=mask.shape
                batch.append(gain.expand(bs*3,l,1).reshape(bs,3,l).transpose(1,2)[mask].cpu())
            gains.append(torch.stack(batch,1))
        assert labels==ref['labels'] and pred==ref['predictions']
        if point=='fixed':
            assert ref['weighted_f1']==read(p/'history.json')[19]['weighted_f1']
        pos=np.concatenate([np.arange(len(data[i]['labels'])) for i in range(len(data))])
        same=np.array(labels)==np.roll(labels,1)
        g=torch.cat(gains).numpy()+1
        a=torch.cat(valid).numpy()
        assert g.min()>=.5 and g.max()<=1.5
        for layer in range(2):
            for i,mod in enumerate('TAV'):
                keep=(pos>0)&a[:,i]&np.roll(a[:,i],1)
                z=g[keep,layer,i]
                y=same[keep]
                rows.append(dict(mode=mode,fold=int(session[-1]),seed=t['seed'],point=point,
                    layer=layer+1,slot=mod,n=len(z),mean=z.mean(),std=z.std(),shift=z[~y].mean(),
                    same=z[y].mean(),auc=roc_auc_score(y,z)))
for p in sorted(Path('runs').glob('*')):
    measure(p)
assert len(rows)==288
with open('groups.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
