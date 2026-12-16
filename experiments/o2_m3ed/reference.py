"""M3ED f4 adaptations of MAGTKD fusion and ConFilMER. Run from a frozen workspace."""
import argparse
import ast
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from experiments.o2_m3ed.run import load, batches, f1_score

def read_native(file):
    tree = ast.parse(file.read_text())
    tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom)
                 and n.module in ('transformers', 'model', 'dataset'))]
    scope = {'__name__': 'native_ref'}
    exec(compile(tree, str(file), 'exec'), scope)
    return scope

class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        opts = argparse.Namespace(temp=2., hidden_dim=768, n_head=8, dropout=.5, clsNum=7)
        self.encoder = read_native(Path('native/model.py'))['Transformer_Based_Model'](opts)
        self.audio = nn.Linear(1024, 768)
        self.video = nn.Linear(342, 768)
        self.kd = read_native(Path('native/multimodel_fusion.py'))['Logit_Loss']()

    def forward(self, b, keys, epoch):
        mask = b['umask']
        out = self.encoder(b['t'].transpose(0,1), self.audio(b['a']).transpose(0,1),
                           self.video(b['v']).transpose(0,1), mask.float(),
                           b['qmask'].argmax(-1), mask.sum(1).tolist())
        t,a,v = [z[mask] for z in out[:3]]
        y = b['y'][mask]
        loss = F.cross_entropy(t,y)
        for x, w in [(a,.01),(v,.08)]:
            loss = loss + w * (F.cross_entropy(x,y) + self.kd(x,t))
        return t,loss

class ConFilMER(nn.Module):
    def __init__(self, root):
        super().__init__()
        sys.path.insert(0, str(Path('native').resolve()))
        from model_our import Model, FocalLoss
        self.encoder = Model('GRU',768,1024,150,100,100,100,512,2,200,10,10,
                            n_classes=7, dropout=.4, graph_type='hyper', use_GCN=True,
                            D_m_v=342, D_m_a=1024, modals='avl', att_type='concat_DHT',
                            dataset='M3ED', use_modal=True, norm='BN', num_L=3, num_K=3)
        for tag in 'abcd':
            setattr(self.encoder,'normBN'+tag,nn.BatchNorm1d(768))
        self.focal = FocalLoss()
        self.tokens = {k:[list(r['Text']) for r in d['Dialog'].values()]
                       for movie in json.loads((root/'annotation.json').read_text()).values()
                       for k,d in movie.items()}

    def forward(self,b,keys,epoch):
        mask=b['umask']
        t,a,v,q=[b[k].transpose(0,1) for k in ['t','a','v','qmask']]
        out=self.encoder([t]*4,q,mask.float(),mask.sum(1).tolist(),
                         [self.tokens[k] for k in keys],None,a,v,epoch)
        y=b['y'][mask]
        loss=sum(self.focal(z,y) for z in out[:4])
        a,t,v=[F.normalize(x,dim=-1) for x in out[4:7]]
        for x in [v,a]:
            logits=x@t.T/.5
            indices=torch.arange(len(y),device=y.device)
            loss=loss+(F.cross_entropy(logits,indices)+F.cross_entropy(logits.T,indices))/2
        return out[0],loss

@torch.no_grad()
def evaluate(model,rows,epoch):
    model.eval()
    true,pred=[],[]
    for keys,b in batches(rows,'cuda',batch_size=16):
        z,_=model(b,keys,epoch)
        assert torch.isfinite(z).all()
        true.extend(b['y'][b['umask']].tolist())
        pred.extend(z.argmax(-1).tolist())
    return dict(wf1=100*f1_score(true,pred,average='weighted'),
                acc=100*np.mean(np.equal(true,pred)),
                class_f1=(100*f1_score(true,pred,average=None,labels=range(7),zero_division=0)).tolist())

def run(name,seed,folder):
    root=Path('/data2/yb/datasets/M3ED/official')
    file=next(root.glob('Asent_wav2vec*cls*'))
    data=load(root,file)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    mag=name=='magtkd'
    model=(Fusion() if mag else ConFilMER(root)).cuda()
    num=30 if mag else 15
    opt=(torch.optim.AdamW if mag else torch.optim.Adam)(model.parameters(),lr=1e-4,weight_decay=1e-6 if mag else 3e-5)
    if mag:
        w=len(data['train'])
        schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:min(i/w,(num*w-i)/((num-1)*w)))
    folder.mkdir(exist_ok=False)
    info=dict(name=name,seed=seed,epochs=num,feature=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
              torch=torch.__version__,selection='val_wf1',parameters=sum(p.numel() for p in model.parameters()),
              source={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),*Path('native').glob('*.py')]})
    (folder/'config.json').write_text(json.dumps(info,indent=2))
    best=-1
    for e in range(num):
        start=time.time()
        model.train()
        for i,(keys,b) in enumerate(batches(data['train'],'cuda',True,16)):
            opt.zero_grad()
            z,loss=model(b,keys,e)
            assert z.shape==(int(b['umask'].sum()),7) and torch.isfinite(loss)
            loss.backward()
            if i==0:
                assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            opt.step()
            if mag:
                schedule.step()
        val=evaluate(model,data['val'],e)['wf1']
        if val>best:
            best=val
            epoch=e+1
            state={k:v.cpu().clone() for k,v in model.state_dict().items()}
        print(name,seed,e+1,val,time.time()-start,flush=True)
    torch.save(state,folder/'best.pt')
    model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True))
    assert abs(evaluate(model,data['val'],epoch-1)['wf1']-best)<1e-5
    report=dict(seed=seed,epoch=epoch,val_wf1=best,**evaluate(model,data['test'],epoch-1))
    (folder/'metrics.json').write_text(json.dumps(report,indent=2))
    print(report)

if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]))
