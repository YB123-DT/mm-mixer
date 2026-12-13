from run import *
import csv
import numpy as np
os.environ['AXIS_MODE']='baseline'
torch.set_num_threads(1)
rows=[]
@torch.inference_mode()
def measure(p):
    mode,session,key=p.name.split('-')
    os.environ['RELATION_MODE']=mode
    c=read(p/'config.json')
    t=c['training']
    model=build_model(MixerConfig(**c['model'])).cuda().eval()
    data=CSSDialogueDataset(t['pickle'],'iemocap','dev',dialogue_ids=c['dev_dialogue_ids'])
    loader=DataLoader(data,batch_size=32,collate_fn=collate_dialogues)
    pos=np.concatenate([np.arange(len(data[i]['labels'])) for i in range(len(data))])
    branches=model.blocks[1].temporal.relation
    for point in ('fixed','best_dev'):
        ck=torch.load(p/(point+'.pt'),map_location='cpu')
        model.load_state_dict(ck if point=='fixed' else ck['model'],strict=True)
        ref=read(p/(point+'_predictions.json'))
        assert ref==evaluate(model,loader,torch.device('cuda'))
        y=np.asarray(ref['labels'])
        a=np.asarray(ref['predictions'])
        for cut,which in [('intra',[0]),('inter',[1]),('both',[0,1])]:
            handles=[branches[i].register_forward_hook(lambda m,x,z:torch.zeros_like(z)) for i in which]
            r=evaluate(model,loader,torch.device('cuda'))
            for h in handles:
                h.remove()
            if cut=='both' and point=='best_dev':
                assert r['weighted_f1']==read(p/'verify.json')['probe']['off'][0]
            b=np.asarray(r['predictions'])
            assert np.array_equal(a[pos==0],b[pos==0])
            def net(mask):
                return ((b!=y)&mask).sum()-((a!=y)&mask).sum()
            rows.append(dict(run=p.name,mode=mode,fold=session,seed=t['seed'],point=point,cut=cut,
                delta=100*(r['weighted_f1']-ref['weighted_f1']),flips=(a!=b).sum(),
                shift=net((pos>0)&(y!=np.roll(y,1))),same=net((pos>0)&(y==np.roll(y,1)))))
for p in sorted(Path('runs').glob('*')):
    measure(p)
assert len(rows)==144
with open('ablation.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
