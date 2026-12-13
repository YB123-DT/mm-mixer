"""Frozen causal O2. Instrument only temporal attention in memory."""
import inspect, os, sys, textwrap, csv, json, types
from pathlib import Path
import torch
import numpy as np
from sklearn.metrics import f1_score
root=Path('../MM_Mixer_O2General_20261212').resolve()
sys.path[:0]=[str(root/'code'),str(root)]
from run import read,sha,CSSDialogueDataset,DataLoader,collate_dialogues,MixerConfig,build_model
from dialogue_mixer.train import move_batch
import dialogue_mixer.model as module
os.environ['AXIS_MODE']='baseline'
torch.set_num_threads(1)
results,audit=[],[]

def write(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def instrument(block,layer):
    t=block.temporal
    assert t.causal and t.speaker_decoupling and t.temporal_upgrade and t.heads==8
    src=textwrap.dedent(inspect.getsource(t.forward))
    anchor='        tracks.append(projection(mixed))'
    assert src.count(anchor)==1
    src=src.replace(anchor,'''        assert not attention.triu(1).any()
        if self.scale is not None:
            # Apply only the incremental correction to strict history or to all values.
            part=mixed.view(b*modalities,length,self.heads,-1)
            if self.history_only:
                part=part-(attention.diagonal(dim1=-2,dim2=-1).unsqueeze(-1)*v).transpose(1,2)
            mixed=mixed+(part*self.scale).reshape_as(mixed)
        tracks.append(projection(mixed))''')
    env=vars(module).copy()
    exec(src,env)
    t.forward=types.MethodType(env['forward'],t)
    t.scale=None

@torch.inference_mode()
def run(p):
    c=read(p/'config.json')
    fold=int(p.name.split('-')[1][-1])
    seed=c['training']['seed']
    assert fold<=4 and seed in (0,1,42)
    assert c['model']['causal'] and c['model']['block_order']=='O2'
    assert sha(p/'best_dev.pt')==read(p/'verify.json')['sha']
    path=Path(c['training']['pickle'])
    assert sha(path)==c['pickle_sha256']
    dev=c['dev_dialogue_ids']
    assert all(d.startswith(f'Ses0{fold}') for d in dev) and not set(dev)&set(c['train_dialogue_ids'])
    data=CSSDialogueDataset(path,'iemocap','dev',dialogue_ids=dev)
    batches=[move_batch(b,'cuda') for b in DataLoader(data,batch_size=32,collate_fn=collate_dialogues)]
    m=build_model(MixerConfig(**c['model'])).cuda().eval()
    m.load_state_dict(torch.load(p/'best_dev.pt',map_location='cpu')['model'],strict=True)
    ref=read(p/'best_dev_predictions.json')
    def flat(b,k):
        return b[k][b['umask']].cpu()
    y=torch.cat([flat(b,'labels') for b in batches]).numpy()
    assert y.tolist()==ref['labels']
    original=[m(b)['logits'] for b in batches]
    pred=torch.cat([z[b['umask']].argmax(-1) for z,b in zip(original,batches)]).cpu().numpy()
    assert pred.tolist()==ref['predictions']
    for i,block in enumerate(m.blocks):
        instrument(block,i)
    positions=np.concatenate([np.arange(len(data[i]['labels'])) for i in range(len(data))])
    shift=(y!=np.roll(y,1))&(positions>0)
    same=~shift&(positions>0)
    groups={'all':positions>=0,'first':positions==0,'shift':shift,'same':same,
            'shift5':shift&(positions>=5),'same5':same&(positions>=5)}
    for z,b in zip(original,batches):
        torch.testing.assert_close(m(b)['logits'],z,atol=0,rtol=0)
    patterns={'long':[1,1,1,0,0,0,0,0],'short':[0,0,0,0,0,0,1,1],
              'tilt':[-2/3,-2/3,-2/3,0,0,0,1,1]}
    for source in ('whole','history'):
      for pattern,weights in patterns.items():
       for strength in (-.5,.5):
        name=f'{source}_{pattern}_{strength}'
        for block in m.blocks:
            block.temporal.scale=torch.tensor(weights,device='cuda').float().view(1,1,8,1)*strength
            block.temporal.history_only=source=='history'
        q=torch.cat([m(b)['logits'][b['umask']].argmax(-1) for b in batches]).cpu().numpy()
        if source=='history':
            assert np.array_equal(q[positions==0],pred[positions==0])
        for g,mask in groups.items():
            a,b=pred[mask],q[mask]
            labels=y[mask]
            scores=lambda x:f1_score(labels,x,labels=range(6),average=None,zero_division=0)*100
            results.append(dict(fold=fold,seed=seed,cut=name,group=g,n=len(a),
                base_err=sum(a!=labels),err=sum(b!=labels),fixed=sum((a!=labels)&(b==labels)),
                broken=sum((a==labels)&(b!=labels)),flips=sum(a!=b),
                base=100*f1_score(labels,a,average='weighted'),wf1=100*f1_score(labels,b,average='weighted'),
                **dict(zip(c['classes'],scores(b)-scores(a)))))
    audit.append(dict(run=p.name,checkpoint=sha(p/'best_dev.pt'),input=c['pickle_sha256'],epoch=read(p/'best_dev_metrics.json')['epoch'],n=len(y),source=c['source_commit']))
    print(p.name,len(y),flush=True)

for p in sorted((root/'runs').glob('baseline-Ses0*')):
    run(p)
assert len(audit)==12 and sum(r['n'] for r in audit)==17430
assert len(results)==12*12*6
write('effects.csv',results)
Path('audit.json').write_text(json.dumps(audit,indent=2)+'\n')
