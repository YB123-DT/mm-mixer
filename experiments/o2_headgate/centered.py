"""Frozen diagnostic only. Label-free bounded rescaling of learned gain deviations."""
from run import *
from dialogue_mixer.train import move_batch
import inspect,textwrap,types,csv
import dialogue_mixer.model as module
import numpy as np
from sklearn.metrics import f1_score
os.environ.update(AXIS_MODE='baseline',HEAD_GATE='dynamic')
torch.set_num_threads(1)
rows=[]
@torch.inference_mode()
def measure(p):
    c=read(p/'config.json')
    t=c['training']
    m=build_model(MixerConfig(**c['model'])).cuda().eval()
    data=CSSDialogueDataset(t['pickle'],'iemocap','dev',dialogue_ids=c['dev_dialogue_ids'])
    batches=[move_batch(b,'cuda') for b in DataLoader(data,batch_size=32,collate_fn=collate_dialogues)]
    pos=np.concatenate([np.arange(len(data[i]['labels'])) for i in range(len(data))])
    for block in m.blocks:
        layer=block.temporal
        src=textwrap.dedent(inspect.getsource(layer.forward))
        old='gain = 0.5*torch.tanh(gain)'
        assert src.count(old)==1
        env=vars(module).copy()
        exec(src.replace(old,old+'\n    gain = ((gain.view(b,3,length,1)-self.center)*self.factor).clamp(-.5,.5).reshape_as(gain)'),env)
        layer.forward=types.MethodType(env['forward'],layer)
    train=CSSDialogueDataset(t['pickle'],'iemocap','train',dialogue_ids=c['train_dialogue_ids'])
    assert set(train.dialogue_ids).isdisjoint(data.dialogue_ids)
    train_batches=[move_batch(b,'cuda') for b in DataLoader(train,batch_size=32,collate_fn=collate_dialogues)]
    for point in ('fixed','best_dev'):
        ck=torch.load(p/(point+'.pt'),map_location='cpu')
        m.load_state_dict(ck if point=='fixed' else ck['model'],strict=True)
        ref=read(p/(point+'_predictions.json'))
        y=np.array(ref['labels'])
        basepred=np.array(ref['predictions'])
        for block in m.blocks:
            block.temporal.center=0
            block.temporal.factor=1
        # Each layer uses the unmodified training-pass mean for each valid slot pair.
        store=[[],[]]
        for b in train_batches:
            out=m(b)
            a=out['available'].transpose(1,2)
            mask=a[:,:,1:] & a[:,:,:-1]
            for i,block in enumerate(m.blocks):
                gain=block.temporal.last_gain.reshape_as(a)
                store[i].append(torch.stack(((gain[:,:,1:]*mask).sum((0,2)),mask.sum((0,2)))))
        for i,block in enumerate(m.blocks):
            total,n=torch.stack(store[i]).sum(0)
            assert (n>0).all()
            block.temporal.center=(total/n).view(1,3,1,1)
        for k in (0,10,-10,50,-50):
            for block in m.blocks:
                block.temporal.factor=k
            pred=torch.cat([m(b)['logits'][b['umask']].argmax(-1) for b in batches]).cpu().numpy()
            if k==0 and point=='best_dev':
                assert sum(pred!=basepred)==read(p/'verify.json')['probe']['off'][1]
            assert np.array_equal(pred[pos==0],basepred[pos==0])
            def change(mask):
                return 100*((pred[mask]!=y[mask]).mean()-(basepred[mask]!=y[mask]).mean())
            rows.append(dict(run=p.name,point=point,factor=k,flips=sum(pred!=basepred),
                delta=100*(f1_score(y,pred,average='weighted')-ref['weighted_f1']),
                shift=change((pos>0)&(y!=np.roll(y,1))),same=change((pos>0)&(y==np.roll(y,1)))))
for p in sorted(Path('runs').glob('dynamic-*')):
    measure(p)
assert len(rows)==120
with open('centered.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
