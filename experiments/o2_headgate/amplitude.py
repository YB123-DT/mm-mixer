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
        exec(src.replace(old,old+'\n    gain = (gain*self.factor).clamp(-.5,.5)'),env)
        layer.forward=types.MethodType(env['forward'],layer)
    for point in ('fixed','best_dev'):
        ck=torch.load(p/(point+'.pt'),map_location='cpu')
        m.load_state_dict(ck if point=='fixed' else ck['model'],strict=True)
        ref=read(p/(point+'_predictions.json'))
        y=np.array(ref['labels'])
        basepred=np.array(ref['predictions'])
        for k in (1,0,10,-10,50,-50):
            for block in m.blocks:
                block.temporal.factor=k
            pred=torch.cat([m(b)['logits'][b['umask']].argmax(-1) for b in batches]).cpu().numpy()
            if k==1:
                assert np.array_equal(pred,basepred)
            assert np.array_equal(pred[pos==0],basepred[pos==0])
            def change(mask):
                return 100*((pred[mask]!=y[mask]).mean()-(basepred[mask]!=y[mask]).mean())
            rows.append(dict(run=p.name,point=point,factor=k,flips=sum(pred!=basepred),
                delta=100*(f1_score(y,pred,average='weighted')-ref['weighted_f1']),
                shift=change((pos>0)&(y!=np.roll(y,1))),same=change((pos>0)&(y==np.roll(y,1)))))
for p in sorted(Path('runs').glob('dynamic-*')):
    measure(p)
assert len(rows)==144
with open('amplitude.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
