import sys,torch
from experiments.o2_seedkd.views import inputs,SEEDS,wf,ROOT
from pathlib import Path
import numpy as np
ds=sys.argv[1]
torch.set_num_threads(1)
def train_batches(split):
    if ds in ('iemocap','meld'):
        import kd
        return list(kd.loader(kd.setup(ds,0),'train'))
    from experiments.o2_m3ed.run import load,batches
    import json
    cfg=json.loads((ROOT.parent/'O2_M3ED_20261213'/ds/'config.json').read_text())
    root=Path('/data2/yb/datasets/M3ED/official')
    return [dict(b,labels=b['y']) for _,b in batches(load(root,root/cfg['pickle'])[split],'cpu')]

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
        out.append((b['labels'][v],z,e))
    hook.remove()
    return [torch.cat(x) for x in zip(*out)]

def rival(p,y):
    return p.scatter(1,y[:,None],-1).argmax(1)


@torch.no_grad()
def intervene(net,data,mode):
    parts=[]
    for b in data:
        v=b['umask'].bool()
        if mode=='history':
            x={k:b[k][v].unsqueeze(1) for k in ('t','a','v','umask','qmask')}
            index=x['umask'].bool()
        else:
            x=dict(b)
            x.pop('physical_available',None)
            x[mode]=torch.zeros_like(b[mode])
            index=v
        z=net(x)
        parts.append((z['logits'] if isinstance(z,dict) else z)[index])
    return torch.cat(parts)

def generate():
    sets={}
    for j,(net,test,ref,path) in enumerate(inputs(ds)):
        if j==0:
            sets=dict(test=test,train=train_batches('train'))
            if ds in ('f1','f4'):sets['dev']=train_batches('val')
        for split,data in sets.items():
            y,z,e=collect(net,data)
            if split=='test':
                if 'predictions' in ref:
                    assert np.array_equal(y,ref['labels']) and np.array_equal(z.argmax(1),ref['predictions'])
                else:assert abs(wf(y.numpy(),z.argmax(1).numpy())-ref['wf1'])<1e-6
            d=dict(y=y,z=z,e=e,b=net.classifier.bias.detach(),lens=torch.cat([b['umask'].sum(1) for b in data]))
            if j<3:
                for mode in ['a','t','v','history']:
                    d[mode]=intervene(net,data,mode)
                    assert torch.isfinite(d[mode]).all()
            torch.save(d,ROOT/f'{ds}_{split}_{j}.pt')
            print(j,split,len(y),flush=True)

if __name__=='__main__':generate()
