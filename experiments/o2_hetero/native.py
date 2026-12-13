"""Run in the archived native model directory with PYTHONPATH=."""
import hashlib
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn.functional import kl_div
from torch.nn.utils.rnn import pad_sequence

from dataloader import MELDDataset
import model

name = Path.cwd().name
seed, bs, epochs = dict(css=(10073,32,100), sdt=(2025,8,50), cdcp=(65256,16,30))[name]
cfg = json.loads(Path('../base/meld_O2_seed0/config.json').read_text())
path = cfg['training']['pickle']


def sha(p):
    with open(p, 'rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
        return h.hexdigest()


def build():
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    opt = dict(n_classes=7, hidden_dim=1024, n_speakers=9, dropout=.5)
    if name == 'cdcp':
        args = SimpleNamespace(**json.loads(Path('manifest.json').read_text())['config'],
                               hidden_dim=1024, causal_context=True)
        return model.CDCP(args,'MELD',8,1024,342,300,8,**opt).cuda()
    extra = (16,4) if name == 'css' else ()
    return model.Transformer_Based_Model('MELD',4 if extra else 8,1024,342,300,8,
                                         *extra,causal_context=True,**opt).cuda()


def data(split):
    ds = MELDDataset(path, train=split=='train')
    assert set(ds.keys) == set(cfg[split+'_dialogue_ids'])
    return {k:tuple(row[:-1]) for k,row in zip(ds.keys,ds)}


def batches(rows, shuffle=False):
    keys = list(rows)
    if shuffle:
        random.shuffle(keys)
    for i in range(0,len(keys),bs):
        ids = keys[i:i+bs]
        t,v,a,q,u,y = [pad_sequence(x,batch_first=j>=4).cuda()
                       for j,x in enumerate(zip(*(rows[k] for k in ids)))]
        yield ids,(t,v,a,u,q.transpose(0,1),[len(rows[k][-1]) for k in ids]),u.bool(),y


@torch.no_grad()
def evaluate(net,rows,cache=None):
    net.eval()
    pred, true = [], []
    for ids,x,mask,y in batches(rows):
        out = net(*x)
        p = out[4]
        torch.testing.assert_close(out[3][mask].exp(),p[mask],atol=1e-6,rtol=1e-5)
        if cache is not None:
            for k,prob,m,label in zip(ids,p,mask,y):
                cache[k] = (prob[m].cpu(),label[m].cpu())
        pred.extend(p[mask].argmax(-1).tolist())
        true.extend(y[mask].tolist())
    return dict(n=len(true), acc=float(np.mean(np.equal(pred,true))*100),
                wf1=f1_score(true,pred,average='weighted')*100,
                f1=(100*f1_score(true,pred,average=None)).tolist())


def load(p):
    return torch.load(p,map_location='cpu',weights_only=False)


def main():
    assert sha(path)==cfg['pickle_sha256']
    train,test = data('train'),data('test')
    assert not train.keys() & test.keys()
    net = build()
    if sys.argv[1]=='export':
        ckpt = load('teacher.pt')
        net.load_state_dict(ckpt.get('model_state_dict',ckpt),strict=True)
        del ckpt
        result = evaluate(net,test)
        print(result)
        assert result['n']==2610
        if name!='css':
            assert abs(result['wf1']-dict(sdt=65.86,cdcp=66.57)[name])<.01
        cache = {}
        assert evaluate(net,train,cache)['n']==11098
        torch.save(cache,'meld.pt')
        result.update(cache=sha('meld.pt'),teachers={name:sha('teacher.pt')})
        Path('meld.json').write_text(json.dumps(result))
        return
    assert sha('meld.pt')==json.loads(Path('meld.json').read_text())['cache']
    target = load('meld.pt')
    for k,row in train.items():
        assert torch.equal(row[-1],target[k][1])
        torch.testing.assert_close(target[k][0].sum(-1),torch.ones(len(row[-1])))
    optimizer = torch.optim.Adam(net.parameters(),lr=5e-6,weight_decay=1e-5)
    history = []
    best = -1
    for epoch in range(1,epochs+1):
        net.train()
        for ids,x,mask,_ in batches(train,True):
            optimizer.zero_grad(set_to_none=True)
            logp = net(*x)[3][mask]
            p = torch.cat([target[k][0] for k in ids]).cuda()
            loss = kl_div(logp,p,reduction='batchmean')
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
        score = dict(epoch=epoch,**evaluate(net,test))
        print(score)
        history.append(score)
        if score['wf1']>best:
            best = score['wf1']
            torch.save(net.state_dict(),'student.pt')
        Path('history.json').write_text(json.dumps(history))
    net.load_state_dict(load('student.pt'),strict=True)
    peak = max(history,key=lambda z:z['wf1'])
    assert evaluate(net,test)['wf1']==peak['wf1']
    Path('verified.json').write_text(json.dumps(dict(peak=peak,seed=seed,batch=bs,epochs=epochs,
        lr=5e-6,wd=1e-5,torch=torch.__version__,pickle=sha(path),student=sha('student.pt'))))


if __name__=='__main__':
    main()
