import csv,sys,torch
from experiments.o2_seedkd.views import inputs,SEEDS,wf,ROOT
from pathlib import Path
import numpy as np
ds=sys.argv[1]
torch.set_num_threads(1)
def train_batches():
    if ds in ('iemocap','meld'):
        import kd
        return list(kd.loader(kd.setup(ds,0),'train'))
    from experiments.o2_m3ed.run import load,batches
    import json
    cfg=json.loads((ROOT.parent/'O2_M3ED_20261213'/ds/'config.json').read_text())
    root=Path('/data2/yb/datasets/M3ED/official')
    return [dict(b,labels=b['y']) for _,b in batches(load(root,root/cfg['pickle'])['train'],'cpu')]

@torch.no_grad()
def collect(net,data):
    rows=[]
    hook=net.classifier.register_forward_pre_hook(lambda m,x: rows.append(x[0]))
    out=[]
    for b in data:
        v=b['umask'].bool()
        z=net(b)
        z=(z['logits'] if isinstance(z,dict) else z)[v]
        h=rows.pop()[v].reshape(len(z),3,-1)
        w=net.classifier.weight.reshape(len(net.classifier.weight),3,-1)
        e=torch.einsum('nmd,cmd->nmc',h,w)
        torch.testing.assert_close(e.sum(1)+net.classifier.bias,z,atol=2e-5,rtol=1e-5)
        out.append((b['labels'][v],z.softmax(-1),e))
    hook.remove()
    return [torch.cat(x) for x in zip(*out)]

def rival(p,y):
    return p.scatter(1,y[:,None],-1).argmax(1)

def audit(split,items,writer):
    y=items[0][0]
    assert all(torch.equal(x[0],y) for x in items)
    q=torch.stack([x[1] for x in items[:3]]).mean(0)
    t=rival(q,y)
    if split=='train' and ds in ('iemocap','meld'):
        bank=torch.load('T1_A1/'+ds+'.pt',weights_only=False)
        torch.testing.assert_close(q,torch.cat([v[0] for v in bank.values()]),atol=2e-6,rtol=0)
    i=torch.arange(len(y))
    for seed,(_,p,e) in zip(SEEDS,items[3:]):
        s=rival(p,y)
        wrong=p.argmax(1)!=y
        margins=torch.stack([a[i,:,y]-a[i,:,s] for _,_,a in items[:3]])
        top=margins.argmax(2)
        agree=(top==top[0]).all(0)&(margins.amax(2)>0).all(0)
        correct=q.argmax(1)==y
        for name,mask in [('all',y>=0),('error',wrong),('conf_error',wrong&(p.max(1).values>=.75)),('different_error',wrong&(t!=s)),('same_error',wrong&(t==s))]:
            n=int(mask.sum())
            def count(a):return int((a&mask).sum())
            writer.writerow([ds,split,seed,name,n,count(t!=s),count(correct),count(q[i,y]>q[i,s]),count(agree),count(agree&correct),wf(y.numpy(),p.argmax(1).numpy())])
items={'test':[],'train':[]}
for net,data,ref,path in inputs(ds):
    if not items['train']:train=train_batches()
    y,p,e=collect(net,data)
    if 'predictions' in ref:
        assert np.array_equal(y,ref['labels']) and np.array_equal(p.argmax(1),ref['predictions'])
    else:assert abs(wf(y.numpy(),p.argmax(1).numpy())-ref['wf1'])<1e-6
    items['test'].append((y,p,e))
    items['train'].append(collect(net,train))
with (ROOT/(ds+'.csv')).open('w') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow('dataset split seed group n different teacher_correct teacher_prefers_y slot_agree agree_correct wf1'.split())
    for k,v in items.items():audit(k,v,writer)
